"""Aggregate frozen diagnostic snapshots. Reports job-by-start exposures, not independent runs."""
import json
from pathlib import Path
from statistics import median
from collections import Counter

ROOT=Path(__file__).resolve().parent
def load(p):
    return json.loads(p.read_text())

def summarize_training(rows):
    q=[x['summary'] for x in rows]
    stats={}
    for key in ('steps','updates','agents','frames','episodes','active_episodes','skip_norm','net_norm','abs_shaping','shaping','native_scaled'):
        v=[r[key] for r in q]
        stats[key]=[sum(v),min(v),median(v),max(v)]
    for key in ('kl_sparse','critic_sparse'):
        arr=[v for r in q for v in r[key]]
        stats[key]=[len(arr),min(arr),median(arr),max(arr)]
    c=Counter()
    for r in rows:c.update(r.get('counts',{}))
    return dict(n=len(rows),statistics=stats,counters=c)

def evaluate(rows):
    trials,episode_effects,interventions=Counter(),Counter(),Counter()
    for row in rows:
        a=row['active']
        d=row['paired']['net']
        m=a['at8']['mean']
        trials.update(rows=1,local_unscored=int(m is None),positive=int(d>0),negative=int(d<0),tie=int(d==0),
                      local_gain=int(m is not None and m>0),
                      both_gain=int(m is not None and m>0 and d>0),
                      local_gain_loss=int(m is not None and m>0 and d<0))
        episode_effects.update(row['paired'])
        episode_effects.update({k:a[k] for k in ('active','aligned','ambiguous','changed_without_entry',
                                                   'changed_entry_command','steps','attack_commands','displaced_1','displaced_base',
                                                   'entry_group_rotated_by8','reentry_by_exit4','terminal_before_handoff') if k in a})
        episode_effects.update({'at8_'+k:a['at8'][k] for k in ('n','better','worse','tie','early','unmeasurable')})
        interventions.update(row['initial_action'])
    return dict(trials=trials,episodes=episode_effects,actions=interventions)
result={}
for src in ('dev','train'):
    if not (ROOT/(src+'.json')).is_file(): continue
    rows=list(load(ROOT/(src+'.json')).values())
    if src=='dev':
        result[src]=dict(all=evaluate(rows),by_metric={m:evaluate([x for x in rows if x['metric']==m])
            for m in sorted(set(r['metric'] for r in rows))},
            by_arm={m:evaluate([x for x in rows if x['arm']==m]) for m in 'ABCD'},
            by_warm={str(int(m)):evaluate([x for x in rows if x['warm']==m]) for m in (False,True)})
    else:
        result[src]={p:summarize_training([x for x in rows if x['phase']==p]) for p in ('pilot','finish')}
(ROOT/'summary.json').write_text(json.dumps(result,indent=2,sort_keys=True)+'\n')
if 'dev' in result:
    print(result['dev']['all'])
    for k,v in result['dev']['by_metric'].items():print(k,v['trials'],v['episodes']['net'])
if 'train' in result:
    for phase,v in result['train'].items():print(phase,v)

