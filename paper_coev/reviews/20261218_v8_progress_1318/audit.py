"""Review V8 on CPU using synthetic probes and completed development logs only.
Run in RSI-STAR with PYTHONPATH=. baselines/.venv-marl/bin/python -B paper_coev/reviews/20261218_v8_progress_1318/audit.py
"""
from pathlib import Path
from collections import Counter
import json, time, tempfile
import numpy as np
import torch
from paper_coev.coev_v8 import run_v8_1m as v, skill_tasks_v8 as task, scheduler_v8 as sched
from paper_coev.coev_v8.test_v8 import _MockLedgerEnv, _make_obs
from paper_coev.coev_v8.trainer_v8 import collect_primitive_demos_and_bc_v8, train_multi_skill_ppo_v8
from paper_coev.coev_v8.primitives_v8 import BASE_NEURAL_SKILLS_V8 as K
from paper_coev.coev_v5.protocol_v5 import Exclusions,sha
from paper_coev.protocol import validate_panel,assert_paired
from paper_coev.coev_v52b.stats import compare
cpu=torch.device('cpu')
torch.set_num_threads(1)
D=Path(__file__).resolve().parent
R=v.DIR
def write(f,o):
    (D/f).write_text(json.dumps(o, ensure_ascii=False, indent=2,allow_nan=False)+'\n')
def snapshot():
    proto=v.read(R/'protocol.json')
    dev={}
    excl=Exclusions()
    for name,h in proto['panels'].items():
        p=validate_panel(v.read(R/'panels'/(name+'.json')))
        assert p['sha256']==h
        for case in p['cases']:excl.add(case)
    dev['panels']=len(proto['panels'])
    dev['unique_cases']=len(excl.ids)
    dev['time']=time.strftime('%F %T %z')
    for prefix,key in [('exp','dev_explore_150'),('conf','dev_confirm_150')]:
        rows={}
        q={}
        for name in ('prim_single_focus','prim_default'):
            f=R/'stage1_kbase/primitives_eval'/f'{prefix}_{name}.json'
            if not f.exists():continue
            d=v.read(f)
            assert_paired(d,d)
            assert d['panel_sha256']==proto['panels'][key]
            assert len(d['episodes'])==150 and sum(d['outcomes'])==d['wins']
            assert [int(e['won']) for e in d['episodes']]==d['outcomes']
            tel=[e['planner_telemetry'] for e in d['episodes']]
            assert all(sum(t['skill_step_counts'].values())==t['total_alive_agent_steps'] for t in tel)
            rows[name]=dict(wins=d['wins'],n=d['n'],sha=sha(f),mean_parallel_rate=round(np.mean([t['parallel_group_rate'] for t in tel]),4),
                max_per_skill_in_episode=Counter(max(t['skill_invocation_counts'].values()) for t in tel),
                distinct_skills_in_episode=Counter(len(t['skill_step_counts']) for t in tel),
                alive_unit_steps=sum(t['total_alive_agent_steps'] for t in tel),
                true_reentries_lower_bound_episodes=sum(max(t['skill_invocation_counts'].values())>5 for t in tel))
            q[name]=d
        if len(q)==2:
            a,b=q['prim_default'],q['prim_single_focus']
            assert_paired(a,b)
            rows['default_vs_focus']=compare(a['outcomes'],b['outcomes'])
        dev[prefix]=rows
    dev['completed_stage1']=(R/'stage1_kbase/state.json').exists()
    dev['accepted_llm_answers']=len(list(R.glob('calls/*/accepted.json')))
    write('dev.json',dev)
    print('Dev',dev)
def probes():
    report={}
    p=sched.default_neural_kbase_program_v8()
    slots={k:i for i,k in enumerate(K)}
    sid='toy_new'
    slots[sid]=len(slots)
    fake=dict(episodes=[dict(won=False,opening_regime=dict(spawn_layout="spread",melee_count=1,rare_count=0,max_ally_spread=20.))])
    rescue=task.autonomous_qd_task_v8(1,fake,K)
    trial=task.insert_trial_rule_into_program_v8(p,sid,rescue)
    # A contact with an isolated ally meets the scope. Record unit roles and goals explicitly.
    av=np.ones((5,11),np.float32)
    av[:,0]=0
    pts=[(3.,3.),(23.,23.),(24.,22.),(24.,24.),(22.,23.)]
    uid=[1,0,0,0,2]
    o1=_make_obs(pts,[1.]*5,uid,enemy_vis=True)
    o0=_make_obs(pts,[1.]*5,uid,enemy_vis=False)
    s=sched.TeamSkillSchedulerV8(trial,slots,None,1,device=cpu)
    s.reset_env(0,obs=o0,avail=av)
    st,sk,*_=s.plan_step_assignments(0,o0,av)
    pre=list(sk)
    s.step_idx[0]+=1
    st,sk,roles,gms,g,*_=s.plan_step_assignments(0,o1,av)
    report['auto_rescue']=dict(pre_contact=pre,isolated=st['isolated_ally_id'],on_contact=sk,roles=roles,goal_modes=gms,
        isolated_direction=g[st['isolated_ally_id'],:2].tolist())
    # Eligibility: a task can be structurally legal but impossible before first sighting.
    bad=task.autonomous_qd_task_v8(2,fake,K)
    bad.update(active_phase='pre_contact',target_cells=list(task.CELLS))
    assert bad['trigger_hints']['require_low_hp_enemy']
    task.validate_skill_task_v8(bad,K)
    good=task.autonomous_qd_task_v8(3,fake,K)
    good.update(target_cells=list(task.CELLS),active_phase='any')
    task.validate_skill_task_v8(good,K)
    # Even when no unit enters the new slot, a rule can reroute other units.
    shadow=task.autonomous_qd_task_v8(3,fake,K)
    shadow.update(target_cells=list(task.CELLS),target_group='colossus_only',partner_group='none',active_phase='first_contact')
    task.validate_skill_task_v8(shadow,K)
    o=_make_obs(pts,[1.]*5,[1,0,0,0,0],enemy_vis=True)
    def route(program):
        s=sched.TeamSkillSchedulerV8(program,slots,None,1,device=cpu)
        s.reset_env(0,obs=o,avail=av)
        return s.plan_step_assignments(0,o,av)[1]
    base_ids=route(p)
    modified=route(task.insert_trial_rule_into_program_v8(p,sid,shadow))
    report['empty_target']=dict(validated=True,old=base_ids,with_new_rule=modified,actual_new_users=modified.count(sid))
    with tempfile.TemporaryDirectory(dir=D) as td:
        root=Path(td)
        bc=collect_primitive_demos_and_bc_v8(_MockLedgerEnv(4),root/'bc',demo_steps=64,bc_epochs=2,batch_seqs=8,chunk_len=4,seed=11,device=cpu)
        for label,t in [('impossible',bad),('active',good)]:
            program=task.insert_trial_rule_into_program_v8(p,sid,t)
            z=train_multi_skill_ppo_v8(_MockLedgerEnv(4),Path(bc['v8_bc_ckpt']),program,slots,[sid],
                {**v.BASE_ARCHETYPES,sid:t['behavior_archetype']},root/label,label,freeze_shared=True,
                warm_copy_from=(t['parent_skill_id'],sid),weights_by_skill={sid:t['reward_weights']},
                total_env_steps=48,rollout_len=4,ppo_epochs=1,warmup_critic_updates=1,device=cpu)
            report[label]={k:z[k] for k in ['total_native_steps','actor_updates','trainable_agent_steps_total','trainable_max_delta','max_frozen_skill_drift','skill_steps_total']}
            report[label]['checkpoint_saved']=Path(z['ckpt']).exists()
    # Real counts are ledger-dependent. Projection using reported worker counts only.
    a=[(n//24)*24 for n in (v.STAGE1_BC_DEMO,v.STAGE1A_ATOMIC,v.STAGE1B_COOP)]
    b=[(n//12)*12 for n in (*v.ROUND_EXPLORE_STEPS,*v.ROUND_HANDOVER_STEPS)]
    report['budget_projection']=dict(stage1=a,stage2=b,full=sum(a+b),gen=a[0]+1536*round((1e6-a[0])/1536))
    report['source_hashes']={f.name:sha(f) for f in Path(v.__file__).parent.glob('*.py')}
    write('probes.json',report)
    print(report)
if __name__=='__main__':
    probes()
    snapshot()
