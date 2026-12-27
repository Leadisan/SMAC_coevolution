"""After evaluation: test all proposed follow-up gates on archived trajectories, no retraining."""
from evidence import *
import csv
def run():
    results=[]
    for s in SEEDS:
        d=path(s)
        plan=read(d/'F.plan.json')
        props=read(d/'calls/F'/str(plan['attempt'])/'response.json')['candidates']
        data={}
        for k in ['Bfull','Ifull','Ioff','noD','neither']:
            if k in ('noD','neither'):
                with np.load(Z/'held'/str(s)/(k+'.npz'))as f:q={h:f[h]for h in f.files}
            else:_,q=local(d,k)
            e=signals(props,*fields(q),blank())[2]
            data[k]=np.stack([np.stack([v[q['ep']==i,:,1].any(0) for i in range(q['ep'].max()+1)])for v in e])
        for i,h in enumerate(props):
            row=dict(s=s,proposal=i,name=h['name'],chosen=int(plan['pick']==i),purpose=h['purpose'])
            for k,z in data.items():row[k]=int(z[i].any(1).sum())
            for label,a,b in [('dev','Ifull','Ioff'),('held','noD','neither'),('growth','Ifull','Bfull')]:
                u,v=data[a][i],data[b][i]
                for key,x,y in [('on',u,v),('off',v,u)]:
                    row[label+key]=int((x.any(1)&~y.any(1)).sum())
                    row[label+key+'unit']=int((x&~y).sum())
            results.append(row)
    with (Z/'candidates.csv').open('w',encoding='utf-8-sig')as f:
        w=csv.DictWriter(f,fieldnames=list(results[0]));w.writeheader();w.writerows(results)
    for i in range(3):
        a=[x for x in results if x['proposal']==i]
        print(i,{k:sum(v[k]for v in a)for k in list(a[0])[5:]})
if __name__=='__main__':run()
