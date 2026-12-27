"""Descriptive feature diversity. Never enters proposal selection or training."""
from audit import *
from evidence import fields,local,center
from itertools import combinations

def run():
    groups=['P10B','I','S','F']
    plans=[]
    for g in groups:
        for s in SEEDS:
            file=(OLD/str(s)/'B.plan.json') if g=='P10B' else path(s)/(g+'.plan.json')
            v=read(file)
            if v['invent']:plans.append((g,s,v['invent'][0]))
    size=len(plans)
    U=np.zeros((size*4,size*4));H=np.zeros((size,size))
    for s in SEEDS:
        _,q=local(path(s),'Bfull')
        args=fields(q)
        state,act=compute(*args[:4]);state['lead']=args[-1][:,:,None].astype('f')
        inp={**state,**act}
        X=[];gates=[]
        for _,_,h in plans:
            z=(expr(h['gate'],state)>0)&(args[1][:,:,:1]==0)
            v=np.stack([z*expr(f,inp).clip(-1,1) for f in h['features']],axis=-1)
            a=center(v,args[1])
            X.append(a.astype('f'))
            gates.append((np.max(np.abs(a.reshape(-1,11,4)),axis=(1,2))>1e-6).astype('f'))
        Y=np.concatenate(X,axis=1);A=np.stack(gates)
        U+=Y.T@Y;H+=A@A.T
    sims=(U.reshape(size,4,size,4)**2).sum((1,3))
    den=np.sqrt(np.maximum(0,np.diag(sims)))
    cka=sims/np.maximum(1e-12,den[:,None]*den[None,:])
    jac=H/np.maximum(1,np.diag(H)[:,None]+np.diag(H)[None,:]-H)
    records=[];summary={}
    for i,j in combinations(range(size),2):
        g,s,u=plans[i];f,t,v=plans[j]
        records.append(dict(a=g,b=f,s=s,t=t,name1=u['name'],name2=v['name'],cka=cka[i,j],jaccard=jac[i,j],num1=H[i,i],num2=H[j,j]))
    for x,y in [(g,g)for g in groups]+[('I','F'),('S','F'),('P10B','F')]:
        sub=[v for v in records if v['a']==x and v['b']==y and (x==y or v['s']==v['t']) and min(v['num1'],v['num2'])>0]
        if sub:summary[x+'_'+y]=dict(n=len(sub),**{k:float(np.mean([v[k]for v in sub]))for k in ('cka','jaccard')})
    save(Z/'diversity.json',summary);table('diversity.csv',records)
    print(summary)
if __name__=='__main__':run()
