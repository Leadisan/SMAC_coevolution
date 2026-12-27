"""First-assignment to terminal distance from archived episode indices only."""
from pathlib import Path
from collections import Counter
from statistics import median
import json
W=Path(__file__).resolve().parent
J=Path('paper_coev/runs/bicoskill_v14_1m_s7100/jobs')
load=lambda p:json.loads(p.read_text())
def counts(episodes):
    gap=[]; direct=[]; cuts=0
    for ep in episodes:
        if ep['win'] is None:
            cuts+=1
            continue
        initial=ep['start']//8
        first=initial+ep['entries']['2']
        terminal=initial+ep['steps']-1
        d=terminal-first
        assert d>=0
        gap.append(d)
        direct.append((.995*.975)**d if first//128==terminal//128 else 0.)
    return dict(complete=len(gap),cuts=cuts,median_remaining=median(gap),direct=sum(w>0 for w in direct),
                indirect_only=sum(w==0 for w in direct),mean_terminal_coefficient=sum(direct)/len(direct),
                coefficient_lt_point1=sum(w<.1 for w in direct))
all_eps=[];groups={};errors=[];stats=[];weights=[];kl=[];n=0
for tag in sorted(load(W/'train_manifest.json')):
    if '_train_2_pilot_' not in tag:continue
    j=load(J/tag/'job.json')
    q=load(J/tag/'result.json')
    assert j['kind']=='train' and q['phase']=='pilot' and q['stats']['steps']==32768
    task=j['lib']['2']['task']
    weights.append(task['reward'])
    stats.append(q['stats'])
    kl.extend(h['last']['kl'] for h in q['history'] if 'kl' in h['last'])
    n+=q['stats']['steps']//1024
    group=groups.setdefault(task['metric'],[])
    active=[e for e in q['archive']['episodes'] if '2' in e['entries']]
    assert len(active)==q['stats']['active_episodes']
    all_eps.extend(active)
    group.extend(active)
result=dict(overall=counts(all_eps),by_metric={k:counts(g) for k,g in groups.items()},
            rollout_blocks=n,sparse_kl_records=len(kl),sparse_kl_median=median(kl),
            tasks=len(weights),positive={k:sum(w[k]>0 for w in weights) for k in weights[0]},
            targets_approach_contradiction=sum(bool(w['close'] and w['separate']) for w in weights),
            stats={k:[sum(t[k] for t in stats),min(t[k] for t in stats),median(t[k] for t in stats),max(t[k] for t in stats)]
                   for k in ('updates','active','steps','frames','episodes','active_episodes')})
(W/'horizon.json').write_text(json.dumps(result,indent=2,sort_keys=True)+'\n')
print(result)

