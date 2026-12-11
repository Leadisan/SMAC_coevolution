"""Round-level checks on public contract, paired returns and evidence-gated decisions."""
from collections import Counter
from math import comb
from pathlib import Path
from native_groups import HERE,HIST,ROOT,sha,read,write

def run():
    figs={}; pvals=[]
    source=read(HIST/'arms/split_muster.json')['sources']
    assert all(sha(ROOT/p)==h for p,h in source.items())
    for k in range(2,6):
        t=read(HERE/f'tree_{k}.json')
        v=read(HERE/f'confirmation_{k}.json')
        assert t['module_sha']==sha(HERE/'group_policy.py') and t['manifest_sha']==sha(HERE/'holdout.json')
        assert v['tree_sha']==sha(HERE/f'tree_{k}.json') and len(v['cases'])==48
        s=v['summary']; pvals.append((s['exact_one_sided'],k))
        active=[c for c in v['cases'] if c['changed_steps']]
        figs[k]=dict(tree=t['tree'],development=t['fitted_selection'],validation=s,
                     triggered_branch_counts=dict(Counter(c['arm'] for c in v['cases'] if c['start'] is not None)),
                     directional_changes={'gain':[c['seed'] for c in v['cases'] if c['win']>0],
                                          'loss':[c['seed'] for c in v['cases'] if c['win']<0]},
                     changed_mean_net=(sum(c['delta']['net'] for c in active)/len(active) if active else None))
    good=True
    for j,(p,k) in enumerate(sorted(pvals)):
        good=good and p<=.05/(len(pvals)-j)
        s=figs[k]['validation']
        figs[k]['holm_win_significant']=good
        figs[k]['qualified']=bool(good and s['gains']>s['losses'] and s['local_delta_means'].get('net',0)>0)
    write(HERE/'decision.json',{'protocol':sha(HERE/'protocol.json'),'holdout':sha(HERE/'holdout.json'),
          'source_count':len(source),'groups':figs,'retained_fallback':'split_muster after native frozen K1/P0. Single-agent tail was explicitly frozen with no newly admitted rule.',
          'outcome':'Skill-family win claims corrected jointly over 2/3/4/5; each cardinality uses the same 48 independent paired full games as a test, therefore do not sum as 192 independent scenarios. A negative family test keeps original.'})
    for k,v in figs.items():print(k,v['qualified'],v['validation'])
if __name__=='__main__':run()
