"""Summarize only the 150 development cases, with no test reads."""
from pathlib import Path
import json,statistics
from collections import Counter
D=Path(__file__).resolve().parent
a=json.loads((D.parents[1]/'runs/bicoskill_v8_1m_s2000/stage1_kbase/kbase_eval/exp_kbase_default.json').read_text())
eps=a['episodes']
assert len(eps)==150
summary={}
for c in sorted(set(e['planner_telemetry']['opening_cell'] for e in eps)):
    for w in [0,1]:
        es=[e for e in eps if e['planner_telemetry']['opening_cell']==c and int(e['won'])==w]
        key=c+('_win' if w else '_loss')
        tel=[e['planner_telemetry'] for e in es]
        pre=[t['phase_skill_steps'].get('pre_contact',{}) for t in tel]
        summary[key]=d=dict(n=len(es),pre_contact=sum(bool(x) for x in pre),regroup_before_contact=sum('sk_regroup_form' in x for x in pre),
                first_contact_skills=dict(sum((Counter(t['phase_skill_steps'].get('first_contact',{})) for t in tel),Counter())))
        for nm in ['max_ally_spread','first_death_step','engage_spread','multi_drop_steps','focus_conc','contact_steps','ep_len']:
            vals=[(e|e['diag']|e['opening_regime']|e['bd'])[nm] for e in es]
            d[nm]=round(statistics.mean(vals),4)
        print(key,d)
(D/'openings.json').write_text(json.dumps(summary,indent=2)+'\n')
groups={}
for e in eps:
    t=e["planner_telemetry"]
    cell=t["opening_cell"]
    key="pre_contact" if t["phase_skill_steps"].get("pre_contact") else "immediate_contact"
    g=groups.setdefault(cell,{}).setdefault(key,dict(n=0,wins=0,regroup=0))
    g['n']+=1
    g['wins']+=int(e['won'])
    g['regroup']+=int('sk_regroup_form' in t['phase_skill_steps'].get('pre_contact',{}))
print(groups)
(D/'by_contact.json').write_text(json.dumps(groups,indent=2)+'\n')
