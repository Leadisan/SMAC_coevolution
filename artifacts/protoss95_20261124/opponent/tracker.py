"""Estimate which ally each visible opponent is following from public history."""
import math
from pathlib import Path
import json
R={73:(.1,.5),74:(6.,.625),4:(7.,1.)}
def d(a,b):return math.hypot(a[0]-b[0],a[1]-b[1])
def dot_move(point,old,now):
    dx=now[0]-old[0];dy=now[1]-old[1];ax=point[0]-old[0];ay=point[1]-old[1]
    return (ax*dx+ay*dy)/max(.01,math.hypot(dx,dy)*math.hypot(ax,ay))
def row(u,old,foe,prev_foe,first,is_first,is_last,minimum,firstmin,lost):
    p=u[1];q=foe[1];oldp=old[1];oldq=prev_foe[1];g=d(p,q);previous=d(oldp,oldq)
    gap=g-R[foe[0]][0]-R[foe[0]][1]-R[u[0]][1]
    dmg=max(0.,old[2]+old[3]-u[2]-u[3]);travel=d(q,oldq)
    near=1.*(g<minimum+.05);aligned=dot_move(oldp,oldq,q) if travel>.12 else 0.
    return [-g/8.,-(g-minimum)/5.,near,-first/8.,float(first<firstmin+.05),
            min(1.,travel)*aligned,aligned*max(0.,min(1.,gap)), min(1.,max(0.,2-gap)),
            min(1.,dmg/18.)*float(gap<2.),float(is_last),float(is_last)*near,
            float(is_first)*near,(previous-g)/2.,float(is_last and travel<.15),
            aligned*float(not is_last),float(lost)*near]
class Decoder:
    def __init__(self,beta=None):
        self.beta=beta;self.initial={};self.prior={};self.old_us={};self.old_vs={};self.follow={}
    def step(self,us,vs):
        if not self.initial:self.initial={k:v[1] for k,v in us.items()}
        rows={};pred={}
        for e,v in vs.items():
            if not us:continue
            first=e not in self.prior
            distances={a:d(v[1],u[1]) for a,u in us.items()};nearest=min(distances.values())
            if first:self.prior[e]={a:d(self.initial[a],v[1]) for a in self.initial}
            fmin=min(self.prior[e][a] for a in us);last=self.follow.get(e)
            feats={a:row(u,self.old_us.get(a,u),v,self.old_vs.get(e,v),self.prior[e][a],first,a==last,
                         nearest,fmin,last is not None and last not in us) for a,u in us.items()}
            if self.beta is None:
                if first:pred[e]=min(us,key=lambda a:self.prior[e][a])
                elif last in us:pred[e]=last
                else:pred[e]=min(us,key=distances.get)
            else:pred[e]=max(us,key=lambda a:sum(w*x for x,w in zip(feats[a],self.beta)))
            rows[e]=feats
        self.old_us=us;self.old_vs=vs;self.follow.update(pred)
        return rows,pred
class LiveDecoder(Decoder):
    def update(self,s):
        def pack(u):return [u['unit_type_id'],[round(k,3) for k in u['position']],round(u['health'],3),round(u['shield'],3)]
        us={a:pack(u) for a,u in s['allies'].items() if u['alive']};vs={e:pack(u) for e,u in s['visible_enemies'].items()}
        self.step(us,vs)
