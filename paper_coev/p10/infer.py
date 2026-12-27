"""Stratified seed x opening inference. All values use 0/1 episode pairs."""
from core import *
def contrasts(v,g):
    a,b,aa,ab,ba,bb,b0,old,new,nil,pm,both=[v[k].astype(float)for k in ['A','B','AA','AB','BA','BB','B0','only_old','only_new','neither','minusP','minusPD']]
    main=dict(growth=b-a,latest=bb-ba,additional=bb-b0,match=bb-ba-ab+aa,bank_interaction=bb-old-new+nil)
    link=dict(growth_reach=g['B']-g['A'],predecessor_reach=g['only_old']-g['minusPD'],pair_interaction=bb-old-pm+both)
    aux=dict(new_with_P=bb-old,new_without_P=pm-both,P_with_new=bb-pm,P_without_new=old-both,
             new_without_old=new-nil,old_with_new=bb-new,old_without_new=old-nil,prior_vs_none=ba-b0,
             early_match=aa-ab,early_added=aa-v['A0'],late_on_early=ab-v['A0'],early_base=v['A0']-a,late_base=b0-b)
    return dict(primary=main,sequence=link,auxiliary=aux)

def infer(v,g):
    allgroups=contrasts(v,g)
    rows=[];arr=[]
    for family,group in allgroups.items():
        for key,x in group.items():
            assert x.shape==(18,80)
            per=x.sum(1)
            diff=int(x.sum())
            entry=dict(family=family,key=key,point=round(100*x.mean(),6),net=diff,positive=int((per>0).sum()),negative=int((per<0).sum()),
                 tie=int((per==0).sum()),units=per.astype(int).tolist(),blocks=[round(100*x[i::3].mean(),5)for i in range(3)],
                 strata=[round(100*x[:,i::4].mean(),5)for i in range(4)])
            if key not in ['bank_interaction','match','pair_interaction']:
                assert np.isin(x,[-1,0,1]).all()
                entry.update(saved=int((x>0).sum()),lost=int((x<0).sum()))
            rows.append(entry);arr.append(x)
    X=np.stack(arr).astype(float);r=np.random.default_rng(101806)
    def draw(n,b):
        return np.hstack([r.choice(np.arange(i,n,b),(200,n//b)) for i in range(b)])
    out=[]
    for _ in range(100):
        a,b=draw(18,3),draw(80,4)
        w=np.zeros((200,80))
        np.add.at(w,(np.arange(200)[:,None],b),1)
        d=(X.reshape(-1,80)@w.T).reshape(len(X),18,200)
        val=d[:,a,np.arange(200)[:,None]].sum(2)
        # Independent check over resampled rows using direct pair indexing.
        if len(out)<2:
            ref=np.stack([X[:,i[:,None],j].sum((1,2)) for i,j in zip(a,b)],axis=1)
            assert np.array_equal(val,ref)
        out.append(val)
    draws=np.concatenate(out,axis=1)
    for row,x in zip(rows,draws):
        intervals=lambda n:(100*np.percentile(x,[2.5/n,100-2.5/n])/1440).round(6).tolist()
        row['ci95']=intervals(1)
        if row['family']!='auxiliary':row['adjusted']=intervals(len(allgroups[row['family']]))
    return rows
