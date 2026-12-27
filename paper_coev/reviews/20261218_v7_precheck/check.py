"""CPU review of running V7. Only writes into this review directory.
Run with project baselines/.venv-marl/bin/python -B. No live LLM, SC2 or GPU.
"""
import os, sys, json, re, tempfile, time, ast, inspect
from pathlib import Path
from collections import Counter
from unittest.mock import patch

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
sys.path.insert(0, str(ROOT))
os.environ.update(CUDA_VISIBLE_DEVICES="", OPENBLAS_NUM_THREADS="1", OMP_NUM_THREADS="1", MKL_NUM_THREADS="1")
from paper_coev.config import configure_runtime
configure_runtime()
import torch
import numpy as np
from paper_coev.coev_v7 import run_v7_1m as v, contracts_v7 as c, trainer_v7 as tr
from paper_coev.coev_v7.diagnostics_v7 import diagnose_active_plan_3way, autonomous_qd_next_contract
from paper_coev.coev_v5.protocol_v5 import sha, Exclusions
from paper_coev.protocol import validate_panel, case_to_spec
from paper_coev.coev_v62.test_v62 import _make_obs, _MockLedgerEnv
from paper_coev.coev_v41.networks_v41 import load_v41_model, EntityTransformerV41ActorCritic
from paper_coev.vec_env import get_obs_layout
from paper_coev.coev_v5.ledger_env import read_journal
torch.set_num_threads(1)
R = v.DIR
C = Path(v.__file__).parent
log = R.parent / "_logs/v7_1m.log"
read = v.read
D = torch.device("cpu")

def record(path, obj):
    (HERE / path).write_text(json.dumps(obj, indent=2, sort_keys=True, ensure_ascii=False, allow_nan=False)+'\n')

def panels():
    proto = read(R/'protocol.json')
    assert sha(v.INIT_BACKBONE_CKPT) == proto['init_backbone_sha']
    ex = Exclusions()
    verified = {}
    for name,h in proto['panels'].items():
        p = validate_panel(read(R/f'panels/{name}.json'))
        assert len(p['cases'])==p['n_episodes'] and p['sha256']==h
        for case in p['cases']:
            ex.add(case)
        verified[name] = len(p['cases'])
    source = Path(v.__file__).read_text()
    tree = ast.parse(source)
    fconf = [n.lineno for n in ast.walk(tree) if isinstance(n,ast.Name) and n.id=='p_fconf' and isinstance(n.ctx,ast.Load)]
    return dict(panel_sizes=verified,distinct=sum(verified.values()),init_sha=proto['init_backbone_sha'],
                final_confirm_read_as_variable=fconf,protocol=sha(R/'protocol.json'),
                nominal_per_round=v.ROUND_SKILL_NATIVE+v.ROUND_SUCC_NATIVE,
                nominal_total=v.N_ROUNDS*(v.ROUND_SKILL_NATIVE+v.ROUND_SUCC_NATIVE),
                source_hashes={p.name:sha(p) for p in C.glob('*.py')})

def actor_diff(init, final):
    ref,_=load_v41_model(Path(init),D)
    end,_=load_v41_model(Path(final),D)
    diffs=[float(torch.max(torch.abs(x.detach()-y.detach()))) for x,y in zip(ref.actor_parameters(),end.actor_parameters(),strict=True)]
    return dict(changed_tensors=sum(n>0 for n in diffs),total=len(diffs),max_abs=max(diffs))

def snapshot():
    out={}
    for p in sorted((R/'skills').glob('*/receipt.json')):
        z=read(p)
        tag=p.parent.name
        files=list((R/('native_skill_'+tag)).glob('worker_*.steps'))
        ledger=sum((read_journal(f) for f in files),Counter())
        assert len(files)==16 and ledger==Counter(z['ledger']) and sum(ledger.values())==z['total_native_steps']
        assert sha(z['primary_ckpt'])==z['primary_sha']
        data=dict(files=len(files),ledger=ledger,recorded_steps=z['total_native_steps'],bank=z['bank_steps'])
        if tag.startswith('k0_'):
            data['actor_vs_initial']=actor_diff(v.INIT_BACKBONE_CKPT,z['primary_ckpt'])
        for sub in ['primary','support']:
            hist=p.parent/sub/'train_log.json'
            if not hist.exists():continue
            t=read(hist)
            units=t['history'][-1]['update']
            phase=re.search(r'\['+re.escape(t['tag'])+r'\] >>> Phase-1 .*? at upd=(\d+)',log.read_text())
            start=int(phase.group(1)) if phase else None
            # Each step here is an outer batch, with up to 4 epochs x 2 minibatches.
            warm={1,2}
            if start:warm.update([start,start+1])
            nonwarm=[i for i in range(1,units+1) if i not in warm]
            data[sub]=dict(updates=units,team_start_from_log=start,
                actor_eligible_batches=nonwarm,
                team_actor_eligible_batches=[i for i in nonwarm if i>=start] if start else None,
                optimizer_steps=t['grad_updates'],audit=t['audit'],log_hash=sha(hist))
        out[tag]=data
    progress={}
    for folder in R.glob('native_*'):
        if not folder.is_dir():continue
        progress[folder.name]=sum(f.read_bytes().count(b' ok\n') for f in folder.glob('worker_*.steps'))
    return dict(snapshot=time.strftime('%Y-%m-%d %H:%M:%S %z'),receipts=out,
                progress_nonatomic=progress,completed_llm_calls=len(list(R.glob('calls/*/accepted.json'))),
                identity=read(R/'stage0/p0_identity.json') if (R/'stage0/p0_identity.json').exists() else None)

def immutable_feedback_tests():
    pts=[(12.,12.),(12.,15.),(15.,12.),(15.,15.),(18.,15.)]
    def obs(visible, hp=None):
        o=_make_obs(pts, hp or [1.]*5, [1,0,0,0,2],enemy_vis=visible)
        if visible:
            j=get_obs_layout('protoss',5)['enemy_start']
            o[o[:,j+1]>0,j+4:j+6]=[.2,0.]
        return o
    # Same single low-vitality enemy disappears for 1 tick, then returns unchanged.
    first=c.canonical_contract_phased_handover(target_scope='compact_balanced',phase_kind='first_contact_window')
    w=c.FunctionalSkillWindowV7(first,obs(True))
    seq=[]
    for vis in [False,True,False]:
        rew,done,info=w.step(obs(vis),False)
        seq.append(dict(visible=vis,shaping=round(rew,4),kills=info['enemy_kills_in_window'],local=info['local_success'],
                        tracked_damage=info['cum_tracked_enemy_dmg'],finished=done))
    for _ in range(13):
        _,done,final=w.step(obs(True),False)
    assert done
    end=c.canonical_contract_phased_handover(phase_kind='endgame_low_count')
    end['handover']['max_hp_drop_abort']=1.
    start=obs(True,[1,1,1,0,0])
    start[:3,get_obs_layout('protoss',5)['enemy_start']+4]=.95
    w=c.FunctionalSkillWindowV7(end,start)
    _,_,info=w.step(obs(True,[1,1,0,0,0]),True)
    no_pid=c.canonical_contract_role_specialist()
    no_pid['roles']['primary_role']='pressured_ranged'
    c.validate_contract_semantics(no_pid)
    frame=obs(True)
    fire,pid=c.check_trigger_predicate(no_pid,frame,{},1,True,False)
    check=c.FunctionalSkillWindowV7(no_pid,frame,primary_id=pid)
    no_role=dict(validated=True,fire=bool(fire),pid=pid,eligible_primary=int(check.p_mask.sum()))
    torch.manual_seed(18888)
    mock=_MockLedgerEnv(n_envs=1)
    bb=EntityTransformerV41ActorCritic(mock.obs_shape,98,11,5,race='protoss').eval()
    env=tr.TeamAwareSkillTrainEnvV7(mock,bb,no_pid,device=D)
    try:env.reset_all()
    except RuntimeError as e:no_role['mock_error']=str(e)
    no_role['mock_ledger']=mock.counts()
    def trial(k,won):
        return dict(case_id=k,won=won,ep_return=10,ep_len=54,opening_regime=dict(spawn_layout="compact",melee_count=1,max_ally_spread=2.),
            diag=dict(first_death_step=20,multi_drop_steps=0),bd=dict(engage_spread=.3,focus_conc=.7),
            planner_telemetry=dict(skill_events=[dict(slot_id='s',local_success=True,exit_reason='horizon_done',allies_lost_in_window=0)]))
    rows=[trial('a',0),trial('b',1)]
    def ev(eps):return dict(n=2,episodes=eps,wins=1,outcomes=[e['won'] for e in eps])
    aligned=diagnose_active_plan_3way('active',ev(rows),{'same':ev(rows)})['failure_counts']
    reversed_order=diagnose_active_plan_3way('active',ev(rows),{'same':ev(rows[::-1])})['failure_counts']
    auto=[autonomous_qd_next_contract(r,ev(rows)) for r in range(1,5)]
    for ctr in auto:c.validate_contract_semantics(ctr)
    return dict(single_enemy_disappears=seq,final_after_reappearance=final,one_death_in_endgame={k:info[k] for k in ('allies_lost_in_window','exit_reason','local_success')},
                accepted_unusable_role=no_role,identical_comparison=aligned,same_episodes_reversed=reversed_order,
                auto_contract_classes=[ctr['skill_class'] for ctr in auto])


def gradient_checks():
    """Exercise real V7 PPO against the repo's CPU mock, not SC2.
    The first-parameter group is actor-only. Count actual nonzero gradients at optimizer.step.
    """
    torch.manual_seed(131)
    lay = get_obs_layout('protoss',5)
    bb=EntityTransformerV41ActorCritic(lay['total'],98,11,5,race='protoss').eval()
    c0=c.canonical_contract_opening_pre()
    c0['handover']['reset_successor_gru']=False
    out={}
    with tempfile.TemporaryDirectory(dir=HERE) as tmp:
        tmp=Path(tmp)
        ck=tmp/'start.pt'
        bb.save(ck)
        for name,cap in [('cap33',33),('extended',None)]:
            vec=_MockLedgerEnv(n_envs=4)
            bank=tr.scan_counterfactual_bank_v7(vec,bb,{},[],'spread_balanced',bank_size=8,seed=101,device=D)
            env=tr.TeamAwareSkillTrainEnvV7(vec,bb,c0,counterfactual_bank=bank,device=D,seed=202)
            counts=Counter()
            original=torch.optim.Adam.step
            def count(self,*a,**kw):
                group=self.param_groups[0]['params']
                flag=any(p.grad is not None and bool(p.grad.abs().max().item()) for p in group)
                counts[('local' if env.local_only_phase else 'team')+('_actor' if flag else '_no_actor')]+=1
                return original(self,*a,**kw)
            with patch.object(torch.optim.Adam,'step',count):
                res=tr.train_functional_skill_ppo_v7(env,ck,tmp/name,'check_'+name,total_skill_steps=96,
                     local_warmup_native_steps=16,rollout_len=4,ppo_epochs=1,warmup_critic_updates=1,
                     max_total_native_steps=cap,device=D)
            out[name]=dict(env_cap_excluding_bank=cap,bank=bank['steps_scanned'],gradient_counts=counts,
                           actor=actor_diff(ck,res['ckpt']),audit=res['audit'])
        # Successor training test through non-warmup, on frozen-skill trajectories.
        vec=_MockLedgerEnv(n_envs=4)
        sid=c0['skill_name']
        reg={sid:v.RegisteredSkillV7(sid,c0,bb,None)}
        res=tr.train_handover_aligned_successor_v7(vec,ck,reg,[v.default_rule_for_skill(sid,c0)],
                tmp/'succ','check_succ',total_env_steps=96,rollout_len=8,ppo_epochs=1,
                warmup_critic_updates=1,device=D)
        out['successor']=dict(triggers=res['skill_triggers_total'],actor=actor_diff(ck,res['ckpt']),
                total_native=res['total_native_steps'],masked_dead=res['dead_slots_in_mask'])
    return out

def no_trigger_budget_probe():
    """Counterexample for a primary/support split where a 2-batch support run never takes a policy step."""
    vec=_MockLedgerEnv(n_envs=2)
    torch.manual_seed(576)
    bb=EntityTransformerV41ActorCritic(vec.obs_shape,98,11,5,race="protoss").eval()
    ctr=c.canonical_contract_cross_role_parallel()
    env=tr.TeamAwareSkillTrainEnvV7(vec,bb,ctr,device=D,partner_model=bb,train_role='support')
    with tempfile.TemporaryDirectory(dir=HERE) as tmp:
        td=Path(tmp)
        bb.save(td/'base.pt')
        rec=tr.train_functional_skill_ppo_v7(env,td/'base.pt',td/'support','check_support',
            total_skill_steps=16,rollout_len=4,ppo_epochs=1,local_warmup_native_steps=0,device=D)
        return dict(actor=actor_diff(td/'base.pt',rec['ckpt']), steps=vec.counts(),
                active=rec['active_samples_total'],optimizer_steps=rec['grad_updates'])

def main():
    info=panels()
    cases=immutable_feedback_tests()
    gradients=gradient_checks()
    gradients['short_support']=no_trigger_budget_probe()
    print('Counterexamples:',cases)
    print('Gradients:',gradients)
    record('checks.json',dict(protocol=info,counterexamples=cases,cpu_mock=gradients))
    current=snapshot()
    record('snapshot.json',current)
    print(current['snapshot'],current['progress_nonatomic'])
if __name__=='__main__':
    main()

