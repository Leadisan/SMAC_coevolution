"""Strict seeded SC2 evaluation, with concurrent create/join in fixed-size waves."""
from pathlib import Path
import os
import time
import numpy as np
import torch
from paper_coev.config import ROOT, SMACV2_ROOT, TMP_ROOT
from paper_coev.protocol import case_to_spec
from paper_coev.vec_env import EpisodeTracker, aggregate_eval_results
from .stage1 import (DIR, DisjointPortLedgerEnv, _next_ledger_dir, require, read, sha, save_json, digest,
                     load_v9_policy, assert_paired, validate_panel, PRIMITIVE_SKILLS_V9, default_primitive_program_v9)
from .feedback import TracingScheduler
from .skill_tasks_v9 import opening_cell_from_label

EXP, CONF = 'dev_explore_150', 'dev_confirm_150'
TEST = ('blind_300','ood_roster_150','ood_surrounded_150','blind_6v6_150')
UNIT = ('unit_r1_80','unit_r2_80','unit_r3_80')
DEV = (EXP, CONF, 'p0_audit_48', *UNIT)
PRETEST = 'final_confirm_150'

def panel_for(name):
    require(name in (*DEV,PRETEST,*TEST), 'unknown panel')
    panel = validate_panel(read(DIR/'panels'/(name+'.json')))
    manifest = 'unit_lock.json' if name in UNIT else 'protocol.json'
    require(panel['sha256']==read(DIR/manifest)['panels'][name] and len(panel['cases'])==panel['n_episodes'],
            'panel hash or size changed')
    return panel

def verify(ev,panel,allowed, column):
    assert_paired(ev,ev)
    require(ev['n']==len(panel['cases'])==len(ev['episodes']) and ev['panel_sha256']==panel['sha256'], 'wrong panel')
    require(ev['outcomes']==[e['won'] for e in ev['episodes']] and ev['wins']==sum(ev['outcomes']), 'outcomes')
    require(sum(e['ep_len'] for e in ev['episodes'])==ev['steps'][column]==sum(ev['steps'].values()), 'step totals')
    for i,(e,c) in enumerate(zip(ev['episodes'],panel['cases'])):
        require(e['ep_idx']==i and e['case_id']==c['case_id'] and e['seed']==c['seed'] and e['won'] in (0,1)
                and e['strict_restart'] is True, 'unpaired run')
        t=e['planner_telemetry']
        require(t['backbone_agent_steps']==0 and set(t['skill_step_counts'])<=set(allowed)
                and sum(t['skill_step_counts'].values())==t['total_alive_agent_steps']>0
                and t['total_episode_steps']==e['ep_len'] and len(t['actions_sha256'])==16
                and t['opening_cell']==opening_cell_from_label(e['opening_regime']), 'assignment coverage')

class Pool(DisjointPortLedgerEnv):
    """Retain private native journals also in 6v6, where the legacy constructor is fixed at 5v5."""
    def __init__(self, count, directory, port, units=5):
        require(0<=port and port+count<=162 and units in (5,6), 'unsupported worker layout')
        if units==5:
            super().__init__(count,directory,21800000,port_slot_offset=port)
            return
        self.n_envs,self.race,self.n_units=count,'protoss',units
        self.regime,self.base_seed,self.port_slot_offset='in_dist',21800000,port
        self.directory=Path(directory)
        self.directory.mkdir(parents=True,exist_ok=False)
        self._closed=False
        self.phase=self.runner=None
        self.procs,self.parents,self.logs=[],[],[]
        env={k:v for k,v in os.environ.items() if k.lower() not in
             ('http_proxy','https_proxy','all_proxy','protocol_buffers_python_implementation')}
        env.update(PYTHONDONTWRITEBYTECODE='1',TMPDIR=str(TMP_ROOT),SC2PATH=str(ROOT/'StarCraftII'),
                   CUDA_VISIBLE_DEVICES='',PYTHONPATH=f'{SMACV2_ROOT}:{ROOT}',OMP_NUM_THREADS='1',
                   MKL_NUM_THREADS='1',OPENBLAS_NUM_THREADS='1')
        try:
            for i in range(count):
                self._start(i,env)
            for c in self.parents:
                c.send(('env_info',None))
            infos=[c.recv() for c in self.parents]
            for key in ('n_agents','n_actions','obs_shape','state_shape','episode_limit'):
                require(len({int(info[key]) for info in infos})==1,'worker mismatch')
                setattr(self,key,int(infos[0][key]))
            require((self.n_agents,self.n_actions)==(6,12),'6v6 ABI')
        except BaseException:
            self.close()
            raise

    def waves(self,panel,runner,column):
        require(panel['n_units']==self.n_units and column in ('dev_eval','test_eval'),'evaluator mismatch')
        before=self.counts()
        self.runner=runner
        results=[None]*len(panel['cases'])
        try:
            with self.column(column):
                for c in self.parents:
                    c.send(('eval_mode',None))
                for c in self.parents:
                    require(c.recv() is True,'reset failed')
                for first in range(0,len(results),self.n_envs):
                    cases=panel['cases'][first:first+self.n_envs]
                    live=list(range(len(cases)))
                    obs,avail,initial,trackers,returns={},{},{},{},{}
                    for w in live:
                        self.parents[w].send(('eval_reset',(case_to_spec(cases[w]),True)))
                    for w in live:
                        obs[w],_,avail[w],meta=self.parents[w].recv()
                        initial[w]=meta['initial_state_hash']
                        trackers[w]=EpisodeTracker(self.race)
                        trackers[w].on_reset(obs[w],avail[w])
                        returns[w]=0.
                    runner.reset_envs(live,np.stack(list(obs.values())),np.stack(list(avail.values())))
                    while live:
                        acts=runner.act(np.stack([obs[w] for w in live]),np.stack([avail[w] for w in live]),live,True)
                        for w,a in zip(live,acts,strict=True):
                            require(np.all(avail[w][np.arange(self.n_agents),a]>.5),'illegal action')
                            self.parents[w].send(('step',a.tolist()))
                        active=[]
                        for w,a in zip(live,acts):
                            obs[w],_,avail[w],r,done,info=self.parents[w].recv()
                            returns[w]+=float(r)
                            trackers[w].on_step(obs[w],avail[w],a)
                            if done:
                                item=trackers[w].summarize(bool(info.get('battle_won',False)),returns[w])
                                spec=case_to_spec(cases[w])
                                item.update(ep_idx=first+w,case_id=spec['case_id'],seed=spec['seed'],
                                            strict_restart=True,initial_state_hash=initial[w],spec_meta=spec['meta'],
                                            planner_telemetry=runner.get_env_telemetry(w))
                                results[first+w]=item
                            else:
                                active.append(w)
                        live=active
        finally:
            self.runner=None
        result=aggregate_eval_results(results,panel)
        result['steps']={k:v-before[k] for k,v in self.counts().items()}
        return result

def run_eval(root,label,panel_name,program,slots,ckpt,device,workers,port, *, evaluation=False,
             runner_cls=TracingScheduler,runner_kwargs=None):
    require((panel_name in (*TEST,PRETEST)) if evaluation else (panel_name in DEV),'dev/test boundary')
    column='test_eval' if evaluation else 'dev_eval'
    panel=panel_for(panel_name)
    sig=digest([panel['sha256'],program,slots,sha(ckpt) if ckpt else None,runner_kwargs,runner_cls.__name__])
    path=root/(label+'.json')
    if path.exists():
        d=read(path)
        require(d['signature']==sig,'mismatched cached inputs '+str(path))
    else:
        t=time.monotonic()
        journal=_next_ledger_dir(root,'eval_'+label)
        vec=Pool(workers,journal,port,panel['n_units'])
        try:
            pol=load_v9_policy(ckpt,device)[0].eval() if ckpt else None
            runner=runner_cls(program,slots,pol,workers,device,**(runner_kwargs or {}))
            d=vec.waves(panel,runner,column)
            d.update(signature=sig,journal=str(journal),seconds=round(time.monotonic()-t,2),
                     ckpt_sha=sha(ckpt) if ckpt else None,program_sha=digest(program))
        finally:
            vec.close()
    verify(d,panel,slots if ckpt else PRIMITIVE_SKILLS_V9,column)
    if not path.exists():
        save_json(path,d)
        print('[eval]',label,panel_name,d['n'],'episodes in', d['seconds'],'s',flush=True)
    return d

def parity():
    root=DIR/'preflight/waves'
    ref=read(DIR/'stage1_kbase/primitives_eval/exp_prim_default.json')
    ev=run_eval(root,'primitive',EXP,default_primitive_program_v9(),{},None,torch.device('cpu'),15,140)
    assert_paired(ref,ev)
    diffs={}
    for key in ['won','ep_len','ep_return','bd','diag','opening_regime','planner_telemetry']:
        def field(e):
            if key!='planner_telemetry':
                return e[key]
            return {k:v for k,v in e[key].items() if k!='switch_trace'}
        diffs[key]=sum(field(a)!=field(b) for a,b in zip(ref['episodes'],ev['episodes']))
    # max_reward is initialized once per worker from its first lineup. Check *unscaled*
    # reward exactly, without disclosing any enemy initialization to either planner.
    cases=panel_for(EXP)['cases']
    def scale(first_case):
        team=cases[first_case]['reset_config']['team_gen']['enemy_team']
        return (250+sum(dict(stalker=160,zealot=150,colossus=350)[x] for x in team))/20.
    times=[0]*8
    errors=[]
    for i,(a,b) in enumerate(zip(ref['episodes'],ev['episodes'])):
        w=min(range(8),key=lambda j:times[j])
        times[w]+=a['ep_len']
        errors.append(abs(a['ep_return']*scale(w)-b['ep_return']*scale(i%15)))
    scaled=diffs.pop('ep_return')
    diffs['unscaled_return']=sum(x>1e-7 for x in errors)
    save_json(root/'corrected_parity.json',dict(diffs=diffs,scaled_return_differences=scaled,
              max_abs_raw_reward_difference=max(errors),n=ev['n'],steps=ev['steps'],seconds=ev['seconds']))
    print(diffs,flush=True)
    require(not any(diffs.values()),'batch evaluation changed observed behavior')

if __name__=='__main__':
    parity()
