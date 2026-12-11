from pathlib import Path
import numpy as np
import json,sys,math
from decision import HERE,read
from learn import frames,episode,location
from contest_tree import features,choose
def data(stages,arms,name):
    out=[]
    for s in stages:
        assert s.startswith('train')
        for i in range(1,len(read(HERE/'manifests'/(s+'.json'))['episodes'])+1):
            ep={};tt={}
            for a in arms:
                p=location(s,a,i);ep[a]=episode(p);tt[a]=frames(p)
            assert len({(v['initial_state_sha256'],v['sc2_seed'],v['scenario_sha256']) for v in ep.values()})==1
            used=None
            for k,fs in enumerate(zip(*(tt[a] for a in arms))):
                f=fs[0];assert all(all(f[v]==q[v] for v in ('allies','visible_enemies','masks','before')) for q in fs)
                orders={a:r['actions'] for a,r in zip(arms,fs)}
                if len(set(map(tuple,orders.values())))>1:
                    used=features(f['allies'],f['visible_enemies'],orders,k+1);break
            if used is None:assert len({(ep[a]['outcome'],len(tt[a])) for a in arms})==1
            out.append(dict(panel=s,seed=ep[arms[0]]['sc2_seed'],features=used,out=[int(ep[a]['outcome']=='win') for a in arms]))
    (HERE/'feature_cache'/(name+'.json')).write_text(json.dumps(out,separators=(',',':')));return out
def prepare(rows,arms):
    fs=[r for r in rows if r['features'] is not None];keys=list(fs[0]['features'])
    x=np.array([[r['features'][k] for k in keys] for r in fs]);y=np.array([r['out'] for r in fs],dtype=np.float64)
    diff=y-y[:,0,None];mask=[];cuts=[]
    for j,k in enumerate(keys):
        v=x[:,j];values=np.unique(v)
        if len(values)<2:continue
        thresholds=(values[:-1]+values[1:])/2 if len(values)<12 else np.unique(np.quantile(v,[.1,.2,.35,.5,.65,.8,.9]))
        for t in thresholds:
            m=v<=t
            if m.all() or not m.any():continue
            mask.append(m);cuts.append((k,float(t)))
    return np.array(mask),cuts,diff
def train(rows,arms,depth,minimum,penalty):
    masks,cuts,delta=prepare(rows,arms)
    def grow(idx,d):
        y=delta[idx];n=len(y)
        total=y.sum(0);unc=sum(abs(y));value=total-penalty*np.sqrt(unc)
        sel=int(np.argmax(value));base_score=value[sel]
        leaf=dict(arm=arms[sel],n=n,gain=int(total[sel]),cost=int((y[:,sel]<0).sum()))
        if d<=0 or n<2*minimum:return leaf
        m=masks[:,idx];nl=m.sum(1);nr=n-nl
        ys=m@ y;bad=m@np.abs(y);left=ys-penalty*np.sqrt(bad);right=(total-ys)-penalty*np.sqrt(np.maximum(0,unc-bad))
        # Mild complexity penalty plus candidate-specific uncertainty; do not split if the best
        # descendants would simply repeat the parent's skill everywhere.
        choice=left.max(1)+right.max(1)-base_score
        choice[(nl<minimum)|(nr<minimum)]=-1e7
        i=int(choice.argmax())
        if choice[i]<1.2:return leaf
        k,t=cuts[i];p=m[i];return dict(key=k,cut=t,left=grow(idx[p],d-1),right=grow(idx[~p],d-1))
    return grow(np.arange(len(delta)),depth)
def evaluate(rows,arms,tree):
    y=[r['out'][arms.index(choose(tree,r['features'])) if r['features'] is not None else 0] for r in rows]
    b=[r['out'][0] for r in rows]
    return dict(n=len(rows),wins=sum(y),reference=sum(b),saved=sum(x>q for x,q in zip(y,b)),lost=sum(x<q for x,q in zip(y,b)))
def main(name,stages,arms):
    cache=HERE/'feature_cache'/(name+'.json');rows=read(cache) if cache.is_file() else data(stages,arms,name)
    options=[];table=[]
    for d,l,pen in [(0,30,.5),(1,25,.6),(2,30,.45),(2,45,.70),(3,35,.80),(3,50,1.)]:
        ss={}
        for s in stages:
            tree=train([r for r in rows if r['panel']!=s],arms,d,l,pen)
            ss[s]=evaluate([r for r in rows if r['panel']==s],arms,tree)
        net=sum(v['wins']-v['reference'] for v in ss.values());downs=sum(max(0,v['lost']-v['saved']) for v in ss.values())
        score=net-.2*downs
        options.append((score,-d,d,l,pen));table.append(dict(parameters=[d,l,pen],score=score,groups=ss,net=net))
    _,_,d,l,pen=max(options);tree=train(rows,arms,d,l,pen)
    report=dict(group_cv=table,chosen=[d,l,pen],full_fit=evaluate(rows,arms,tree));model=dict(arms=arms,tree=tree)
    import run
    p=HERE/'models'/(name+'.json');run.n.write(p,model);run.n.write(HERE/'models'/(name+'_fit.json'),report)
    locks={}
    for a in arms:
        q=run.n.arm_path(a);locks.update(run.n.read(q)['sources']);locks.update(run.n.frozen(q))
    for q in (p,HERE/'contest_tree.py',HERE/'contest_fit.py',HERE/'dispatch.py',HERE/'decision.py'):locks.update(run.n.frozen(q))
    run.n.write(run.n.arm_path(name),dict(module=str((HERE/'contest_tree.py').relative_to(run.ROOT)),variant=name,sources=locks))
    print(name,'cv',[(v['parameters'],v['net']) for v in table],'fit',report['full_fit'],flush=True)
if __name__=='__main__':main(sys.argv[1],sys.argv[2].split(','),sys.argv[3].split(','))
