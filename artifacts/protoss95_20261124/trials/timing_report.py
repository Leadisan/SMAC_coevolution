"""Compare delayed reassessment policies against a fixed first opportunity, on a 3 x 32 panel."""
import json
from collections import Counter
from compare import HERE,native

def audit():
    paths=['cross216_k1','retry_commit','retry_three','giant_cover_switch','shot_history_safe']
    outcomes={a:Counter() for a in paths}
    first_differences={a:[] for a in ('retry_commit','retry_three')}
    rows=[]
    for s in ('trainbig1','trainbig2','trainbig3'):
        for i in range(1,33):
            runs={a:native(s,a,i) for a in paths}
            base,trace,_=runs['cross216_k1']
            row=dict(stage=s,i=i,seed=base['sc2_seed'],outcomes={a:ep['outcome'] for a,(ep,_,_) in runs.items()})
            for a,(ep,_,_) in runs.items():
                assert all(ep[k]==base[k] for k in ('sc2_seed','scenario_sha256','initial_state_sha256'))
                outcomes[a][ep['outcome']]+=1
            for a in first_differences:
                ep,other,_=runs[a];observed=None
                for f,g in zip(trace,other):
                    assert all(f[k]==g[k] for k in ('step','before','masks','allies','visible_enemies'))
                    if f['actions']!=g['actions']:
                        observed=dict(step=f['step'],old=f['actions'],new=g['actions'],telemetry=g['tactic']);break
                if observed is None:assert len(other)==len(trace) and base['outcome']==ep['outcome']
                first_differences[a].append(observed)
            rows.append(row)
    contrast={}
    for a,v in first_differences.items():
        dif=[(r['outcomes']['cross216_k1']=='win',r['outcomes'][a]=='win') for r in rows]
        contrast[a]=dict(actual_changed=sum(o is not None for o in v),gains=dif.count((False,True)),lost=dif.count((True,False)))
    result=dict(total=96,totals=outcomes,contrast=contrast,rows=rows,first_differences=first_differences)
    (HERE/'reports/timing_retry96.json').write_text(json.dumps(result,indent=1));print(outcomes,contrast)
if __name__=='__main__':audit()
