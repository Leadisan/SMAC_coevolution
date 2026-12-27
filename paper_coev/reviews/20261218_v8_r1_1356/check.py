"""Read current complete V8 development panels only, preserving the old snapshots."""
from pathlib import Path
from collections import Counter
from statistics import mean
import json,time
from paper_coev.protocol import assert_paired
from paper_coev.coev_v61.contracts_v61 import opening_cell_from_label
from paper_coev.coev_v52b.stats import compare
from paper_coev.coev_v5.protocol_v5 import sha
from paper_coev.coev_v8.skill_tasks_v8 import task_to_trial_rule_v8
D=Path(__file__).resolve().parent
R=D.parents[1]/'runs'/'bicoskill_v8_1m_s2000'
S=R/'stage1_kbase'
def read(p):return json.loads(p.read_text())
out={}
for tag,name in [('exp','dev_explore_150'),('conf','dev_confirm_150')]:
    def panel(p):
        a=read(p)
        assert a['panel_sha256']==read(R/'protocol.json')['panels'][name]
        assert a['n']==len(a['episodes'])==150 and a['wins']==sum(a['outcomes'])
        assert a['outcomes']==[int(e['won']) for e in a['episodes']]
        assert_paired(a,a)
        return a
    k=panel(S/'kbase_eval'/f'{tag}_kbase_default.json')
    pr=panel(S/'primitives_eval'/f'{tag}_prim_default.json')
    assert_paired(k,pr)
    q=out[name]=dict(kbase=k['wins'],primitive=pr['wins'],vs_primitive=compare(k['outcomes'],pr['outcomes']),by_cell={},plans={})
    f=S/'kbase_eval'/f'{tag}_kbase_focus_only.json'
    if f.exists():
        b=panel(f)
        assert_paired(k,b)
        q.update(focus=b['wins'],vs_focus=compare(k['outcomes'],b['outcomes']))
    for i,e in enumerate(k['episodes']):
        t=e['planner_telemetry']
        c=opening_cell_from_label(e['opening_regime'])
        assert c==t['opening_cell']
        field='pre' if t['phase_skill_steps'].get('pre_contact') else 'immediate'
        row=q['by_cell'].setdefault(c,Counter())
        row['n']+=1; row['wins']+=e['won']; row[field+'_n']+=1; row[field+'_wins']+=e['won']
        if f.exists():
            row['focus_wins']+=b['outcomes'][i]
            row['common_loss']+=int(not (e['won'] or b['outcomes'][i]))
    for path in sorted((R/'replan_evals/planonly_prim_r1').glob(f'{tag}_cand*.json')):
        cand=panel(path)
        assert_paired(cand,pr)
        q['plans'][path.stem]=dict(wins=cand['wins'],vs_primitive=compare(cand['outcomes'],pr['outcomes']))
    for g in ['spread','compact']:
        selected=[i for i,e in enumerate(k['episodes']) if opening_cell_from_label(e['opening_regime']).startswith(g)]
        q[g]={'n':len(selected),'wins':sum(k['outcomes'][i] for i in selected)}
    print(name,q)
for key,task_name in [('coev','demand_coev_r1'),('auto','auto_task_r1')]:
    task=read(R/'decisions'/f'{task_name}.json')
    if key=='coev':
        assert task==read(R/'calls'/'demand_coev_r1'/'accepted.json')['answer']
    sid=(('sk_r1_' if key=='coev' else 'sk_')+task['skill_name'])[:40]
    out[key]=dict(rule=task_to_trial_rule_v8(sid,task,read(S/'state.json')['kbase_default_program']['default_fallback']['skill_id']),rewards=task['reward_weights'])
    p=R/('track_'+key)/'r1_explore'/'receipt.json'
    if p.exists():
        rec=read(p)
        assert rec['init_sha']==read(S/'state.json')['kbase_sha']
        assert sha(rec['ckpt'])==rec['final_sha']
        assert rec['trainable_skill_ids']==[sid]
        assert rec['skill_steps_total'][sid]==rec['trainable_agent_steps_total']
        workers=list((R/'ledgers'/(key+'_ex_r1')).glob('worker_*.steps'))
        assert len(workers)==12 and sum(x.read_text().splitlines().count('skill_train ok') for x in workers)==rec['total_native_steps']
        out[key]['last_training_window']=rec['history'][-1]
        out[key]['receipt']={k:rec[k] for k in ['total_native_steps','actor_updates','trainable_agent_steps_total','trainable_max_delta','max_frozen_skill_drift','skill_steps_total','trainable_skill_ids']}
    print(key,out[key])
out['time']=time.strftime('%F %T %z')
(D/'paired.json').write_text(json.dumps(out,ensure_ascii=False,indent=2)+'\n')
