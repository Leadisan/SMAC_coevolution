from history import *
from shot_mode import context,choice,MODES
from collections import Counter
import random
SEEDS=[31,53,79];GRID={'support':[1,2,3],'targeted':[0,1],'ready_partners':[0,1,2],'exposed':[0,1,2],'friendly_hp':[110,145],'enemy_hp':[60,120],'legal':[.5],'advance':[-.1,.7],'geometric_gap':[-1.6,-.5],'team_size':[3,4],'step':[6,14,25],'edge':[4,8],'spread':[6.,17.],'n_ranged':[1,2,3],'n_giant':[0,1],'n_foes':[2,4],'pair_now':[.5],'first_cmd_attack':[.5]}
def collect():
 rows=[]
 for s,n in [('arch_D',40),('arch_V',40),('learn',48)]:
    if not native.manifest(s).exists():continue
    m=native.read(native.manifest(s))
    for i,ep in enumerate(m['episodes'][:n],1):
        if 'stalker' not in ep['episode_config']['team_gen']['ally_team']:continue
        b=archived(s[-1],i,'expanded',True) if s[:5]=='arch_' else fetch(s,NONGIANT,i,True);arms={a:fetch(s,a,i,True) for a in MODES[1:]}
        if not b or not all(arms.values()):raise RuntimeError(('incomplete',s,i))
        be,bt=b;f=None
        for j,r in enumerate(bt):
            raw={a:tr[j] for a,(e,tr) in arms.items()};assert all(z['before']==r['before'] for z in raw.values());triggers=[a for a,z in raw.items() if z['actions']!=r['actions']]
            if triggers:
                f=context(bt[0]['allies'],r,triggers,{a:z['tactic'] for a,z in raw.items()});break
        else:assert all(len(t)==len(bt) and e['outcome']==be['outcome'] for e,t in arms.values())
        rows.append(dict(s=s,i=i,f=f,val={'base':int(be['outcome']=='win'),**{a:int(e['outcome']=='win') for a,(e,t) in arms.items()}}))
 return rows

def eval(rows,trees):
 d=[r['val'][choice(trees,r['f'])]-r['val']['base'] for r in rows];return dict(n=len(d),gains=d.count(1),losses=d.count(-1),net=sum(d))
def fit(rows,seed):
 rng=random.Random(seed);samples=[]
 for s in sorted({r['s'] for r in rows}):
    bunch=[r for r in rows if r['s']==s and r['f']]
    if bunch:samples+=rng.choices(bunch,k=len(bunch))
 def leaf(group):
    best=(0.,'base')
    for a in MODES[1:]:
        d=[r['val'][a]-r['val']['base'] for r in group];g=d.count(1);l=d.count(-1);v=g-l-.80*math.sqrt(g+l)-.25
        if len(d)>=6 and v>best[0]:best=v,a
    return best
 value,tree=leaf(samples)
 for key,ts in GRID.items():
    for t in ts:
        a=leaf([r for r in samples if r['f'][key]<=t]);b=leaf([r for r in samples if r['f'][key]>t]);v=a[0]+b[0]-1.5
        if v>value and a[1]!=b[1]:value=v;tree={'f':key,'t':t,'yes':a[1],'no':b[1]}
 return tree
if __name__=='__main__':
 r=collect();trees=[fit(r,s) for s in SEEDS];folds={}
 for p in ['arch_D','arch_V','learn']:
    mod=[fit([x for x in r if x['s']!=p],s) for s in SEEDS];folds[p]={'trees':mod,'heldout':eval([x for x in r if x['s']==p],mod)}
 out=dict(trees=trees,training=eval(r,trees),folds=folds,individual={str(s):eval(r,[t]*3) for s,t in zip(SEEDS,trees)},train_seeds=SEEDS,features=GRID,rows=r);native.write(HERE/'shot_models.json',out);print(trees,out['training'],{k:v['heldout'] for k,v in folds.items()})
