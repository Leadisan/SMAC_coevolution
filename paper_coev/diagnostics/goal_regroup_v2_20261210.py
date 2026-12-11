"""Same frozen task/optimizer as v1; private option-aware worker fixes reset reuse."""
import argparse
import importlib.util
import json
import os
import subprocess
import sys
from pathlib import Path

import torch

from paper_coev.diagnostics import goal_regroup_20261210 as core
from paper_coev.vec_env import SubprocSMACVecEnv, _FdPipeConn, _set_pdeathsig, CONDA_PYTHON
from paper_coev.protocol import save_json

OUT=core.ROOT/'paper_coev/runs/llm_goal_regroup_20261210_v2'


class SkillNativeVec(SubprocSMACVecEnv):
    def __init__(self,n_envs,race='protoss',regime='pure_reflect',n_units=5,base_seed=1000):
        self.n_envs=int(n_envs); self.race=race; self.regime=regime
        self.n_units=int(n_units); self.base_seed=int(base_seed)
        self.parents=[]; self.procs=[]; self._closed=False
        worker_env=os.environ.copy()
        worker_env.update(PYTHONDONTWRITEBYTECODE='1',TMPDIR=str(core.ROOT/'paper_coev/.tmp'),
            SC2PATH=str(core.ROOT/'StarCraftII'),PYTHONPATH=str(core.ROOT/'baselines/repos/smacv2')+':'+str(core.ROOT))
        worker_env.pop('PROTOCOL_BUFFERS_PYTHON_IMPLEMENTATION',None)
        for k in ('http_proxy','https_proxy','HTTP_PROXY','HTTPS_PROXY','all_proxy','ALL_PROXY'):
            worker_env.pop(k,None)
        py_exe=sys.executable if importlib.util.find_spec('pysc2') is not None else str(CONDA_PYTHON)
        try:
            for i in range(self.n_envs):
                pr,pw=os.pipe(); cr,cw=os.pipe()
                cmd=[py_exe,'-u','-m','paper_coev.diagnostics.skill_worker_20261210',
                     str(pr),str(cw),str(i),race,regime,str(n_units),str(base_seed+i)]
                proc=subprocess.Popen(cmd,stdin=subprocess.DEVNULL,stdout=subprocess.DEVNULL,
                    stderr=subprocess.DEVNULL,pass_fds=(pr,cw),preexec_fn=_set_pdeathsig,env=worker_env)
                os.close(pr);os.close(cw)
                self.parents.append(_FdPipeConn(cr,pw));self.procs.append(proc)
            self.parents[0].send(('env_info',None));self.env_info=self.parents[0].recv()
            for field in ('n_agents','n_actions','obs_shape','state_shape','episode_limit'):
                setattr(self,field,int(self.env_info[field]))
        except BaseException:
            self.close()
            raise


def smoke():
    from baselines.resource_gate import require_idle,active_experiments
    import numpy as np
    gate=require_idle()
    v=SkillNativeVec(1,base_seed=6_102_990)
    try:
        # Repeated reset without playing a battle must reuse ONE SC2 process.
        specs=[core.SMACv2EpisodeFactory(regime='pure_reflect',seed=601+i).next_spec() for i in range(3)]
        process_ids=[]
        for s in specs:
            v.reset_all([s])
            v.parents[0].send(('step',[1]*5));v.parents[0].recv()
            process_ids.append([p['pid'] for p in active_experiments()['active'] if p['executable']=='SC2_x64'])
        assert len(process_ids[0])==1 and all(p==process_ids[0] for p in process_ids)
        # Same case after different preceding resets must also reconstruct exactly.
        s=specs[0];s['seed']=6_102_990
        hashes=[]
        for _ in range(2):
            v.parents[0].send(('eval_reset',(s,True)))
            o,st,av,meta=v.parents[0].recv();hashes.append(meta['initial_state_hash'])
            v.parents[0].send(('step',[1]*5));v.parents[0].recv()
        assert hashes[0]==hashes[1]
        receipt=dict(status='passed',warm_reset_sc2_pids=process_ids,strict_initial_hashes=hashes,
                     native_steps=5,gate=gate)
    finally: v.close()
    receipt['cleanup']=active_experiments()
    save_json(OUT/'native_reset_smoke.json',receipt)
    print(json.dumps(receipt),flush=True)


if __name__=='__main__':
    torch.set_num_threads(1);torch.set_num_interop_threads(1)
    p=argparse.ArgumentParser();p.add_argument('mode',choices=['prepare','smoke','run'])
    mode=p.parse_args().mode
    core.OUT=OUT
    core.SubprocSMACVecEnv=SkillNativeVec
    paths=[Path(__file__),Path(__file__).with_name('skill_worker_20261210.py')]
    if mode=='prepare':
        core.prepare()
        protocol=json.loads((OUT/'protocol.json').read_text())
        protocol['additional_source_hashes']={str(x.relative_to(core.ROOT)):core.sha(x) for x in paths}
        protocol['reset_fix']='Private worker advances launch sentinel when a controller already exists, allowing early option resets to reuse SC2 and strict create_game/join_game.'
        protocol['previous_attempt']='llm_goal_regroup_20261210: interrupted before first 4096-step log; one initial 48-task evaluation completed; training not used. Incomplete training count unavailable, bounded below 4096 steps. Separate reset smoke uses 5 native steps.'
        save_json(OUT/'protocol.json',protocol)
    elif mode=='smoke': smoke()
    else:
        protocol=json.loads((OUT/'protocol.json').read_text())
        assert all(core.sha(core.ROOT/x)==h for x,h in protocol['additional_source_hashes'].items())
        assert json.loads((OUT/'native_reset_smoke.json').read_text())['status']=='passed'
        core.run()
