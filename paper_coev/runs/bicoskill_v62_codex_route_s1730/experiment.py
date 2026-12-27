"""Prospective paired test on fresh, spread-balanced 5v5 cases. No training."""
from pathlib import Path
import sys, json, os, time
from paper_coev.config import configure_runtime
configure_runtime()
from paper_coev.coev_v62 import run_v62_coev as v
from paper_coev.coev_v6.contracts import spec_matches_scope
from paper_coev.protocol import assert_paired, case_to_spec, digest, save_json, validate_panel
from paper_coev.coev_v53.study_v53 import candidates_generic
from paper_coev.coev_v5.ledger_env import LedgerEnv
from paper_coev.coev_v5.protocol_v5 import Exclusions,sha
import torch
torch.set_num_threads(1)
ROOT=Path(__file__).resolve().parent
N=60
WORKERS=20
SEED=17300000
suite="v62_codex_spread_balanced"
panel_path=ROOT/'panels/fresh_60.json'
read=v.read
plans=read(v.DIR/'test_lock.json')["plans"]
ab=plans["p1_fixed_ab"]["rules"]
r_ab=plans["p1_fixed_rally_ab"]["rules"]
assert r_ab[1:]==ab
gen=Path(plans['gen_eq_p3']['backbone'])
rally=Path(read(v.P0_DIR/'skills/rally_team_dv/receipt.json')['ckpt'])
def gate(f):
    return (f['cell']=='spread_balanced' and not f['enemy_visible_t0'] and f['rare_count']==0)
class SeparatePorts(LedgerEnv):
    def _start(self,i,env):
        # Workers 0..15 are reserved for the ongoing V6.2 evaluation.
        super()._start(i+20,env)
        self.parents[-1].index=i  # terminal callback uses local batch index
class Routed(v.ContextSkillCoordinatorV62):
    # Branch before the first action. No win label or privileged information.
    def _try_trigger(self,w,obs):
        choose=gate(self.opening_precall[w]) ^ self.inverse
        if not choose:
            self.used_skill_ids[w].add("rally_team_dv")
        super()._try_trigger(w,obs)
def runner(label):
    if label=='GEN':
        return v.ContextSkillCoordinatorV62(v.load_v41(gen),{},[],WORKERS,v.CPU,race='protoss',history_mode='inherit')
    specs={'rally_team_dv':dict(contract=dict(v.p0_rally_contract(),skill_name='rally_team_dv'),primary_ckpt=rally),
      'p1_xrole_peel_screen':dict(contract=v.p1_xrole_contract(),primary_ckpt=v.P1_PRIM_CKPT,support_ckpt=v.P1_SUPP_CKPT)}
    obj=Routed(v.load_v41(v.BACKBONE_CKPT),v.load_skill_registry(specs),r_ab,WORKERS,v.CPU,race='protoss',history_mode='inherit')
    obj.inverse=label=='inverse'
    return obj

def main():
    checks={str(p):sha(p) for p in [v.P1_PRIM_CKPT,v.P1_SUPP_CKPT,rally,gen,v.BACKBONE_CKPT,v.DIR/'test_lock.json',Path(__file__)]}
    if not (ROOT/'protocol.json').exists():
        ex=Exclusions.historical()
        cases=[]
        for c in candidates_generic(suite,SEED,N*60,regime='in_dist',n_units=5):
            if ex.contains(c) or not spec_matches_scope(case_to_spec(c),'spread_balanced'):continue
            ex.add(c)
            cases.append(dict(c,ep_idx=len(cases)))
            if len(cases)==N:break
        assert len(cases)==N
        panel=validate_panel(dict(schema="paired-smacv2-panels-v1",study="bicoskill_v53",suite=suite,race="protoss",
            regime="in_dist",n_units=5,seed=SEED,n_episodes=N,cases=cases,sha256=digest(cases)))
        save_json(panel_path,panel)
        save_json(ROOT/'protocol.json',dict(history=ex.files,checks=checks,panel=panel['sha256'],n=N,
            planner='Codex, offline upper planner; manual rule frozen before fresh panel outcomes',
            hypothesis='Team rally before AB only in spread_balanced with no enemy visible and zero allied colossi at t0. AB otherwise.',
            primary='adaptive versus fixed AB. Exact two-sided paired McNemar. All 60 openings.',
            secondary=['adaptive versus fixed Rally_AB','adaptive versus GEN','GEN fallback outside gate versus GEN'],
            design='Execute adaptive and inverse in SC2. Recover both static arms by taking the observed route, one whole episode each. GEN run directly.',
            rules=[ab,r_ab],created=time.time()))
    proto=read(ROOT/'protocol.json')
    panel=validate_panel(read(panel_path))
    assert proto['panel']==panel['sha256'] and proto['checks']==checks
    print('Frozen',panel['sha256'],len(proto['history']),flush=True)
    if '--freeze' in sys.argv:return
    results={}
    for label in ['adaptive','inverse','GEN']:
        if (ROOT/(label+'.json')).exists():results[label]=read(ROOT/(label+'.json'))
    folder=ROOT/('native_'+str(time.time_ns()))
    vec=SeparatePorts(WORKERS,folder,SEED+10000)
    try:
        for label in ['adaptive','inverse','GEN']:
            if label in results: continue
            print('starting',label,time.ctime(),flush=True)
            obj=runner(label)
            result=vec.evaluate_panel(panel,obj,column='test_eval')
            assert_paired(results.get('adaptive',result),result)
            assert result['panel_sha256']==proto['panel'] and result['n']==N
            result.update(protocol_sha256=sha(ROOT/'protocol.json'),journal=folder.name)
            save_json(ROOT/(label+'.json'),result)
            results[label]=result
            print(label,result['wins'],result['n'],time.ctime(),flush=True)
        save_json(folder/'counts.json',vec.counts())
    finally:
        vec.close()
    print('exit', [p.poll() for p in vec.procs])
if __name__=='__main__':main()
