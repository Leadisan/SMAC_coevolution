"""Dry-run V7 control flow. Replace every external call, SC2 rollout and training job with in-memory stubs.
No output from this synthetic run is a measurement of performance. Writes only under this review.
"""
from check import HERE, R, D, v, c, record, read
from collections import Counter
from contextlib import redirect_stdout
from unittest.mock import patch
from pathlib import Path
import io, tempfile, json

def dry(count):
    evals=Counter()
    sizes=Counter()
    reqs=Counter()
    offer={}
    class Vec:
        def __init__(self,workers=16,path=None,*a,**kw):
            self.n_envs=workers
            self.name=Path(path).name if path is not None else 'mock6'
        def counts(self):return {}
        def close(self):pass
        def evaluate_panel(self,panel,runner,**kw):return simulate(self,panel)
    def simulate(vec,panel,*args,**kw):
        size=panel['n_episodes']
        key=vec.name
        if key.startswith('native_blind') or key=='mock6':
            key='synthetic_blind'
        evals[key]+=size
        sizes[panel['suite']]+=size
        # Ties throughout. No measurements and no training trajectories.
        eps=[]
        for i,item in enumerate(panel['cases']):
            eps.append(dict(case_id=item['case_id'],seed=item['seed'],initial_state_hash=item['case_id'],strict_restart=True,
                won=i%2, ep_len=50, ep_return=10.,opening_regime=dict(spawn_layout='spread',melee_count=1,max_ally_spread=15.,rare_count=1),
                bd=dict(engage_spread=.2,focus_conc=.5),diag=dict(first_death_step=20,multi_drop_steps=0),
                planner_telemetry=dict(skill_events=[],actions_sha256='mock')))
        return dict(n=size,episodes=eps,panel_sha256=panel['sha256'],outcomes=[e['won'] for e in eps],wins=size//2,win_rate=.5)
    def fake_proposal(name,prompt,schema,run_dir):
        reqs[name.rsplit('_r',1)[0]]+=1
        if name.startswith('demand_'):
            ctr=c.canonical_contract_phased_handover(phase_kind='first_contact_window')
            ctr['skill_name']='test_demand'
            return ctr
        data=json.loads(prompt.splitlines()[-1])
        offers=data['available_successors']
        offer[name]=dict(successors=offers,skills=list(data['skill_catalog']),cards=list(data['strict_capability_cards']))
        reply=dict(diagnosis_summary="Control flow test in isolation",candidate_plans=[
            dict(plan_name='stub'+str(i),successor_id=offers[0],rationale='synthetic ordering only',rules=[]) for i in range(count)])
        v.Draft202012Validator(schema).validate(reply)
        return reply
    def skill(tag,contract,init,successor,spec,rules,steps,*a,**kw):
        c.validate_contract_semantics(contract)
        return dict(total_native_steps=steps,primary_ckpt='mock_'+tag,support_ckpt=None)
    def succ(tag,init,spec,rules,steps,*a,**kw):return dict(total_native_steps=steps,ckpt='mock_'+tag)
    def gen(tag,steps,*a,**kw):return dict(total_steps=2048*((steps+2047)//2048),ckpt='mock_gen')
    with tempfile.TemporaryDirectory(dir=HERE) as td, redirect_stdout(io.StringIO()):
        tmp=Path(td)
        v.save_json(tmp/'protocol.json',read(R/'protocol.json'))
        for p in (R/'panels').glob('*.json'):
            v.save_json(tmp/'panels'/p.name,read(p))
        if not any((tmp/'panels').glob('*.json')):raise RuntimeError('No panel files')
        with patch.multiple(v,ask_llm=fake_proposal,eval_v7_plan=simulate,train_one_skill_v7=skill,
             train_successor_stage_v7=succ,train_monolithic_gen=gen,LedgerEnv=Vec,SubprocSMACVecEnv=Vec,
             load_registry=lambda *a,**kw:{},load_v41=lambda *a,**kw:None,
             ScopedGeneralRunner=lambda *a,**kw:None,ContextSkillCoordinatorV7=lambda *a,**kw:None):
            res=v.run_all(D,16,tmp)
        lock=read(tmp/'test_lock.json')
        eq=[k for k,s in lock['plans'].items() if s==lock['plans']['bicoskill_v7_full']]
        candidates=sum(1 for _ in (tmp/'decisions').glob('confirm_*.json'))
        ids={p['suite']:key for key,p in [(path.stem, read(path)) for path in (tmp/'panels').glob('*.json')]}
        used={k:sizes[panel] for panel,k in ids.items() if k.startswith(('dev_','final_','p0_'))}
        return dict(candidates_per_call=count,proposals=reqs,planning_gates=candidates,preblind_eval_episodes=used,
            preblind_total=sum(used.values()),nominal_budget_with_perfect_skill_caps=lock['rl_budgets'],
            candidate_choices_by_group={name:info['successors'] for name,info in offer.items() if name.endswith('r4')},
            tied_mock_full_identical_to=eq, other_development_breakdown={k:n for k,n in evals.items() if k!='synthetic_blind'})

if __name__=='__main__':
    report=[]
    for n in (1,2,3):
        row=dry(n)
        print(n,row['preblind_eval_episodes'],row['preblind_total'],row['proposals'],row['nominal_budget_with_perfect_skill_caps'])
        report.append(row)
    record('dry_run_counts.json',report)

