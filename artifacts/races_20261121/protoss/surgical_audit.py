from assess import game,HERE
from windows import calc
from experiment import native
import json
CASES={'fan':[('D',55)],'unblock':[('V',26),('V',52)],'tether':[('D',25),('D',31),('D',32)],'openlane':[('V',26),('V',63),('D',61)]}
rows=[]
for arm,scenes in CASES.items():
 for split,i in scenes:
    configs=['four_unit',arm,'one_'+arm,'omit_'+arm]
    eps,traces=zip(*[game(split,a,i,True) for a in configs]); original,candidate,one,omitted=traces
    assert len({e['initial_state_sha256'] for e in eps})==1
    j=next((t for t,(b,c) in enumerate(zip(original,candidate)) if b['actions']!=c['actions']),None)
    if j is None:raise ValueError((arm,i,'no replan'))
    for t in range(j+1):
        assert len({tr[t]['before'] for tr in traces})==1
        if t<j: assert all(tr[t]['actions']==original[t]['actions'] for tr in traces)
    b=original[j]['actions'];c=candidate[j]['actions'];ii=next(i for i in range(len(c)) if b[i]!=c[i]);o=b.copy();o[ii]=c[ii];z=c.copy();z[ii]=b[ii]
    assert one[j]['actions']==o and omitted[j]['actions']==z
    rows.append(dict(strategy=arm,split=split,scene=i,seed=eps[0]['sc2_seed'],step=j+1,actor=f'u{ii}',original_action=b[ii],candidate_action=c[ii],outcomes={k:e['outcome'] for k,e in zip(configs,eps)},alone_window=calc(split,'one_'+arm,i),original_and_omission_share_first_decision=b==z))
out={'conditions':'D/V diagnostic scenes deliberately selected for gains and harms. One differs from old deployment at only one chosen decision, then passes subsequent actions to old deployment with its own observed state. Omit withholds this first change and keeps the candidate thereafter. All four histories and control masks matched through this shared prefix. Outcomes for selected cases support no population estimate.','cases':rows}
(HERE/'reports'/'single_command_interventions.json').write_text(json.dumps(out,ensure_ascii=False,indent=1)+'\n')
for r in rows:
 print(r['split'],r['scene'],r['strategy'],r['step'],r['actor'],r['original_action'],r['candidate_action'],list(r['outcomes'].values()))
