import json,math,random,sys
from pathlib import Path
from analyze import HERE,read_case
from timing_tree import features,compact,choose
def sample(s):
    rows=[]
    for f in sorted((HERE/'games'/s/'joint_focus').glob('*/result.json')):
        h=HERE/'games'/s/'forecast'/f.parent.name
        if not (h/'result.json').exists():continue
        left,x=read_case(h);right,y=read_case(f.parent)
        c=compact(x[0][1])
        for a,b in zip(x,y):
            assert a[:3]==b[:3]
            if a[3]!=b[3]:
                feat=features(a[1],a[2],a[3],b[3],a[0],c);break
        else:feat=None
        rows.append((left['seed'],feat,int(left['outcome']=='win'),int(right['outcome']=='win')))
    return rows
def fit(rows,depth):
    rows=[z for z in rows if z[1] is not None]
    def inner(data,lv):
        diff=[new-old for _,f,old,new in data];net=sum(diff);flips=sum(abs(x) for x in diff)
        z=net-.67*math.sqrt(flips) if flips else 0.
        best=max(0.,z);tree=dict(apply=z>0,support=len(data),net=net)
        if lv==0 or len(data)<22:return best,tree
        for k in data[0][1]:
            vals=sorted(set(r[1][k] for r in data))
            if len(vals)>8:vals=sorted(set(vals[int((len(vals)-1)*q/8)] for q in range(1,8)))
            for cut in vals:
                l=[r for r in data if r[1][k]<=cut];h=[r for r in data if r[1][k]>cut]
                if min(len(l),len(h))<10:continue
                a,ta=inner(l,lv-1);b,tb=inner(h,lv-1)
                if a+b-1.55>best+.001:best=a+b-1.55;tree=dict(key=k,cut=cut,left=ta,right=tb)
        return best,tree
    return inner(rows,depth)[1]
def fit_three(rows):
    trees=[]
    for seed in [37,211,907]:
        rng=random.Random(seed);ds=rng.sample(rows,max(2,int(len(rows)*.87)));trees.append(fit(ds,2))
    return trees
def calc(rows,trees,n):
    votes=lambda f:sum(choose(t,f) for t in trees)
    return sum((b if f is not None and votes(f)>=n else a) for _,f,a,b in rows)
if __name__=='__main__':
    pack={s:sample(s) for s in sys.argv[1:]};rows=sum(pack.values(),[])
    cross={}
    for s,te in pack.items():
        tr=sum([v for k,v in pack.items() if k!=s],[])
        if not tr:continue
        trees=fit_three(tr);cross[s]=dict(n=len(te),base=sum(r[2] for r in te),joint=sum(r[3] for r in te),
                selected=calc(te,trees,2),per_training_seed=[calc(te,[t],1) for t in trees])
    trees=fit_three(rows)
    out=dict(train_seeds=[37,211,907],trees=trees,votes=2,fit_keys=list(pack),cross=cross,fit_counts={s:len(v) for s,v in pack.items()})
    path=HERE/'timing_trained.json'
    if path.exists():assert json.loads(path.read_text())==out
    else:path.write_text(json.dumps(out,indent=2)+'\n')
    print(cross,trees)
