"""Public-state skill router. Only native paired development continuations contribute labels."""
from pathlib import Path
import json
import numpy as np
from hands import choices,joint_features,Old
D=Path(__file__).resolve().parent
TAGS='single_focus hydra_acquire hydra_gap ling_native ling_close bane_cluster bane_front cooldown_move evade_fresh unjam joint_focus joint_contact two_fire hydra_hold ling_acquire pair_kill cover_exit'.split()
def features(f,tag,n):
    return f+[int(tag==s) for s in TAGS]+[int(n==k) for k in (1,2,3,4,5)]
def predict(model,X):
    return np.mean([tree(X,src) for src in model],axis=0)
def tree(x,src):
    j,t,l,r,y=src;x=np.asarray(x);j=np.array(j);t=np.array(t);l=np.array(l);r=np.array(r);y=np.array(y);i=np.zeros(len(x),np.int32);rows=np.arange(len(x))
    for _ in range(9):
        if np.all(l[i]<0):break
        i=np.where(l[i]<0,i,np.where(x[rows,j[i]]<=t[i],l[i],r[i]))
    return y[i]
class Choice:
    needs_base=False
    def __init__(self,name):
        source,kind,seed=name.split('_');self.base=Old('forecast');self.kind=kind;self.t=0
        prefix='clean_model' if source=='clean' else 'branch_model';d=json.loads((D/f'{prefix}_{seed}.json').read_text());self.model=d['trees'];self.tagcounts=d['support']
    def act(self,s,unused):
        base,log=self.base.act(s,None);self.t+=1;n=sum(u['alive'] for u in s['allies'].values())
        if self.kind=='end' and n>3:return base,log
        pool=[(tag,a) for tag,a in choices(s,base,self.t) if self.tagcounts.get(tag,0)>=6]
        if not pool:return base,log
        x=[features(joint_features(s,base,a,self.t),tag,n) for tag,a in pool];vals=predict(self.model,x)
        i=int(np.argmax(vals));tag,act=pool[i];thr={'cautious':.105,'all':.035,'end':.035}[self.kind]
        if vals[i]>thr:return act,dict(skill=tag,score=float(vals[i]),base=base)
        return base,log
