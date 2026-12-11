from audit import *
from option_features import *
from collections import defaultdict
import random
TRAIN=('arch_D','arch_V','arch_X','arch_Y','learn');VAL=('check','fresh');SEEDS=[31,53,79]
def examples(a,s):
    rows=[];m=native.read(native.manifest(s));b='protected_quorum'
    for i,ep in enumerate(m['episodes'],1):
        base=fetch(s,b,i,True);alt=fetch(s,a,i,True)
        if not base or not alt:continue
        oe,ot=base;ae,ct=alt;assert oe['initial_state_sha256']==ae['initial_state_sha256']
        if not in_scope(a,ot[0]['allies']):continue
        f=None
        for x,y in zip(ot,ct):
            assert x['before']==y['before']
            if x['actions']!=y['actions']:
                f=features(ot[0]['allies'],x,x['actions'],y['actions']);break
        if f is None:assert oe['outcome']==ae['outcome'] and len(ot)==len(ct)
        rows.append(dict(s=s,i=i,f=f,g=int(ae['outcome']=='win')-int(oe['outcome']=='win'),base=oe['outcome'],alt=ae['outcome']))
    return rows
def score(rs,trees):
    zs=[r['g'] for r in rs if r['f'] and allowed(trees,r['f'])];return dict(n=len(rs),acted=len(zs),g=zs.count(1),l=zs.count(-1),net=sum(zs))
def fit(rows,seed):
    z=[];rng=random.Random(seed)
    for p in sorted({r['s'] for r in rows}):
        pp=[r for r in rows if r['s']==p and r['f']]
        if pp:z+=rng.choices(pp,k=len(pp))
    best=(0,False)
    rules=[True]+[{'f':f,'t':t,'le':v} for f,ts in GRID.items() for t in ts for v in (True,False)]
    for r in rules:
        rs=[x['g'] for x in z if applies(r,x['f'])];g=rs.count(1);l=rs.count(-1)
        if g<2 or len(rs)<5:continue
        value=g-l-.65*math.sqrt(g+l)-(.9 if isinstance(r,dict) else .35)
        if value>best[0]:best=(value,r)
    return best[1]
if __name__=='__main__':
 op=sys.argv[1];output={}
 for a in sys.argv[2].split(','):
    train=sum((examples(a,s) for s in TRAIN),[]);val=sum((examples(a,s) for s in VAL),[]);trees=[fit(train,k) for k in SEEDS]
    ret={'trees':trees,'train':score(train,trees),'validation':score(val,trees),'naked_train':score(train,[True]*3),'naked_validation':score(val,[True]*3),'train_cases':train,'val_cases':val};output[a]=ret
    print(a,'fit',ret['train'],ret['validation'],'raw',ret['naked_train'],ret['naked_validation'])
 if op!='screen':native.write(HERE/f'{op}.json',dict(arms=output,train=TRAIN,validation=VAL,seeds=SEEDS))
