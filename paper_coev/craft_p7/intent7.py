"""Exploratory audit of planner-defined transitions on already locked greedy trajectories."""
from choices import *
import csv,multiprocessing
def score(seed):
    d=W/'held'/str(seed)/'id'
    index=load(d/'index.json')['traces']
    rows=[]
    for r,prior,post,sibling in [(2,'f111','f112','f102'),(3,'f112','f113','withoutLast')]:
        plan=load(root(seed)/'plans'/('joint2.json' if r==2 else 'f113.json'))
        skills=plan['invent']
        if not skills:continue
        def test(label):
            file=d/index[label]['file']
            assert sha(file)==index[label]['sha']
            with np.load(file)as data:f=data['states'].astype(int);a=data['actions'].astype(int)
            n=f.shape[1]
            legal=legal_at(f[:-1])
            assert np.take_along_axis(legal,a[...,None],-1).all()
            possible=legal.sum(-1)>1
            op=np.zeros((len(skills),n),bool)
            goal=np.zeros_like(op)
            start=vars_at(f[0],'i_')
            for t in range(T):
                inp=settings(f[t],t,start,a[t-1] if t else np.zeros_like(a[0]))
                gates=[np.broadcast_to(expr(v['gate'],inp)>0,(n,3,1))[:,:,0] for v in skills]
                _,_,hits=credit(skills,inp,gates,a[t],f[t+1])
                op|=(np.stack(gates)&possible[t]).any(-1)
                goal|=(np.stack(hits)&possible[t]).any(-1)
            assert (op>=goal).all()
            return op,goal
        before,after,alternate=map(test,(prior,post,sibling))
        for j,v in enumerate(skills):
            totals={}
            for tag,(o,g) in zip(['prior','post','alternative'],[before,after,alternate]):
                totals[tag+'_gate']=int(o[j].sum());totals[tag+'_success']=int(g[j].sum())
            rows.append(dict(team=seed,period=r,skill=v['name'],**totals))
    return rows
if __name__=='__main__':
    with multiprocessing.Pool(6)as pool:rows=[v for rr in pool.map(score,SEEDS) for v in rr]
    with (W/'intents.csv').open('w',encoding='utf-8-sig')as f:
        writer=csv.DictWriter(f,fieldnames=list(rows[0]));writer.writeheader();writer.writerows(rows)
    result={}
    for r in [2,3]:
        p=[v for v in rows if v['period']==r]
        q=result[str(r)]=dict(total=len(p),no_post_gate=sum(v['post_gate']==0 for v in p),
           no_post_success_with_gate=sum(v['post_gate']>0 and v['post_success']==0 for v in p),
           new_opportunity=sum(v['prior_gate']==0 and v['post_gate']>0 for v in p))
        for ref in ['prior','alternative']:
            gap=np.array([v['post_success']-v[ref+'_success'] for v in p])
            q[ref]=dict(up=int((gap>0).sum()),down=int((gap<0).sum()),tie=int((gap==0).sum()))
    save_json(W/'intents.json',result)
    print(result)
