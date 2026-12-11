"""Observable option context at the first moment any firing strategy would change an order."""
from public import *
from collections import Counter
MODES=('base','pair_release','protected_shot','rare_retap')
def context(initial,row,triggers,telemetry):
    first=next(k for k in MODES[1:] if k in triggers);meta=telemetry[first];q=meta['features'].copy();initial_positions=[v[1] for v in initial.values()];q.update(pair_now=int('pair_release' in triggers),first_cmd_attack=int(meta.get('cmd',meta.get('new',1))>=6),spread=max(dist(a,b) for a in initial_positions for b in initial_positions),n_ranged=sum(v[0]==74 for v in initial.values()),n_giant=sum(v[0]==4 for v in initial.values()),n_foes=len(row['visible_enemies']));return q

def predict(tree,f):return tree if isinstance(tree,str) else tree['yes'] if f[tree['f']]<=tree['t'] else tree['no']
def choice(trees,f):
    if f is None:return 'base'
    votes=Counter(predict(t,f) for t in trees);m,n=votes.most_common(1)[0];return m if n>=2 else 'base'
