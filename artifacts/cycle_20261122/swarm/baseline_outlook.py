"""Estimate frozen-policy win probability from public state history. Native trials decide whether a different action helps."""
from pathlib import Path
from math import dist,hypot
import numpy as np
from world_features import HERE,frame
R={1:1.,2:5.85,3:1.1}
class Outlook:
    def __init__(self):
        self.initial=None;self.last=None;self.seen={};self.history=[];self.age=0
    def observe(self,state):
        self.age+=1
        us=state[:5];fo=state[5:];a=us[us[:,5]>0];e=fo[fo[:,5]>0]
        if self.initial is None:self.initial=us.copy()
        for i,q in enumerate(fo):
            if q[5]:self.seen[i]=(q,self.age)
        old=np.array([q for q,t in self.seen.values() if t<self.age and t>=self.age-6],dtype='float32').reshape(-1,6)
        def geometry(z):
            if not len(z):return (0,0)
            vals=[dist(u[1:3],v[1:3]) for u in z for v in z]
            return max(vals),sum(vals)/len(vals)
        def side(z):
            return [len(z),sum(z[:,3])/90,*(sum(z[:,0]==k) for k in (1,2,3)),*(sum(z[z[:,0]==k,3])/90 for k in (1,2,3))]
        def cover(aa,ee):
            rates=[];firing=[]
            for i,u in enumerate(aa):
                ds=sorted(dist(u[1:3],x[1:3])-R[int(x[0])] for x in ee)
                opponents=[x for x in ee if dist(u[1:3],x[1:3])<R[int(x[0])]+.25]
                supports=sum(any(dist(v[1:3],x[1:3])<=R[int(v[0])]+.25 for x in opponents) for j,v in enumerate(aa) if j!=i)
                rates.append((ds[0] if ds else 12,len(opponents),supports))
                firing.append(sum(dist(u[1:3],x[1:3])<=R[int(u[0])]+.25 for x in ee))
            if not rates:return [0]*7
            return [min(x[0] for x in rates),sum(x[1] for x in rates),max(x[1] for x in rates),sum(x[1]>0 and x[2]==0 for x in rates),sum(firing),sum(j>0 for j in firing),min(float(x[3]) for x in aa)/90]
        dh=0 if self.last is None else (sum(self.last[:5,3])-sum(us[:,3]))/24
        self.last=state;self.history.append(dh)
        return [self.age,min(self.age,24)/24,*geometry(self.initial),*side(self.initial),*geometry(a),*geometry(e),*side(a),*side(e),*side(old),*cover(a,e),*cover(e,a),sum(self.history[-3:]),sum(self.history[-8:]),sum((a[:,4]<=8)&(a[:,0]==2))]
def tree_prob(t,x):
    j=0
    while t[0][j]>=0:j=t[2][j] if x[t[0][j]]<=t[1][j] else t[3][j]
    return t[4][j]
