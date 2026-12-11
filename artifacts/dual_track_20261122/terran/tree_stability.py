"""Development-only stability check. Frozen tree used by native tests is left alone."""
import random
from fit import HERE,load,dump,fit,stats
train=load(HERE/'training_records.json')
val=load(HERE/'validation.json')['records']
models=[]
for seed in [11,29,57]:
    rng=random.Random(seed);sample=rng.choices(train,k=len(train))
    _,tree=fit([r for r in sample if r['x']]);models.append(dict(seed=seed,tree=tree,holdout=stats(val,tree)))
for block in ['R1','R2','R3','R4']:
    keep=[r for r in train if r['stage']!=block];other=[r for r in train if r['stage']==block]
    _,tree=fit([r for r in keep if r['x']]);models.append(dict(omit=block,tree=tree,held_block=stats(other,tree),holdout=stats(val,tree)))
dump('tree_stability.json',{'selection_use':'diagnostic only; frozen tree not updated', 'models':models})
print([(m.get('seed',m.get('omit')),m['holdout']['used'],m['holdout']['rescued'],m['holdout']['lost']) for m in models])
