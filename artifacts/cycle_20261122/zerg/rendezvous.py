"""Short opening rescue: a pinned shooter and its reinforcements move to the same feasible firing pocket."""
from cycle_policy import *
class Rendezvous:
    needs_base=False
    def __init__(self,name):
        self.name=name.split('_')[1];self.base=Old('forecast');self.t=0;self.active=None;self.anchor=None;self.bound=None;self.until=0
    def set_point(self,aa,ee):
        # Enumerate overlap of current disengagement routes and the nearest two allied firing envelopes.
        ps=[xy(v) for v in aa.values()];c=center(ps);towards=1 if c[0]<16 else -1
        if not ee:
            front=max(aa,key=lambda a:towards*xy(aa[a])[0])
            foe=None
        else:
            scores={}
            for a,u in aa.items():
                gap=min(dist(xy(u),xy(w))-RADIUS[typ(w)] for w in ee.values())
                buds=sorted(max(0,dist(xy(u),xy(v))-RADIUS[typ(v)]) for b,v in aa.items() if a!=b)
                scores[a]=buds[1]-1.25*gap+.24*towards*(xy(u)[0]-c[0])
            front=max(scores,key=scores.get);foe=min(ee,key=lambda e:dist(xy(aa[front]),xy(ee[e])))
        p=xy(aa[front]);fp=xy(ee[foe]) if foe else [p[0]+towards*5,p[1]]
        cs=[]
        for x in range(max(2,int(min(u[0] for u in ps))-2),min(30,int(max(u[0] for u in ps))+3)+1,2):
            for y in range(max(2,int(min(u[1] for u in ps))-2),min(30,int(max(u[1] for u in ps))+3)+1,2):
                q=x,y
                direct=dist(q,p);flight=max(0,direct-.5)/SPEED[typ(aa[front])]
                # Shooters can support from weapon range; their firing positions differ from the protected unit's position.
                es=vector(q,fp,2.2)
                def eta(a):
                    u=aa[a];g=es if typ(u)!=HYDRA else vector(es,q,4.2)
                    return max(0,dist(xy(u),g)-1.8)/SPEED[typ(u)]
                arrivals=sorted(eta(a) for a in aa if a!=front)
                margin=dist(q,fp)-dist(p,fp)
                if self.name=='relay':v=1.5*max(flight,arrivals[1])+.45*arrivals[2]+.25*arrivals[-1]+1.8*max(0,2.8-margin)
                elif self.name=='rush':v=.85*flight+1.2*arrivals[1]+.55*arrivals[2]+.20*arrivals[-1]+max(0,1.5-margin)
                elif self.name=='evacuate':v=.7*flight+max(flight,arrivals[2])+.28*arrivals[-1]+3.3*max(0,4.8-margin)
                elif self.name=='pivot':v=.65*flight+1.3*arrivals[1]+.5*arrivals[-1]+1.5*max(0,3.8-margin)
                else:v=max(flight,arrivals[1])+.8*arrivals[2]+.35*arrivals[-1]+2.3*max(0,4-margin)
                cs.append((v,direct,q))
        return min(cs)[2],front
    def act(self,s,unused):
        base,log=self.base.act(s,None);self.t+=1
        aa={a:u for a,u in s['allies'].items() if u['alive']};ee=s['visible_enemies'];r=s['relations'];ps=[xy(v) for v in aa.values()]
        if self.active is None:self.active=max(dist(p,z) for p in ps for z in ps)>7.5
        if not self.active or len(aa)<3 or self.t>24:return base,log
        if not self.anchor or self.name=='pivot' and self.t in (5,10) and len(aa)==5:
            self.anchor,self.bound=self.set_point(aa,ee);self.until=self.t+4
        q=self.anchor
        if self.bound not in aa or sum(dist(q,p)<4.8 for p in ps)>=min(4,len(aa)) and self.t>3:
            self.active=False;return base,log
        a0=self.bound;pr=xy(aa[a0]);fx=1 if q[0]<16 else -1
        fp=xy(min(ee.values(),key=lambda v:dist(pr,xy(v)))) if ee else [q[0]+fx*5,q[1]]
        near=vector(q,fp,2.4);far=vector(q,fp,-1.8)
        result=base.copy();changed={}
        for a,u in aa.items():
            p=xy(u);k=typ(u);j=index(a);legal=[e for e in ee if r[a][e]['smac_attack_available']];danger=[e for e,w in ee.items() if r[a][e]['distance']<=RADIUS[typ(w)]+2.2]
            if a==a0:goal=q
            elif self.name=='rush':goal=near
            elif k==HYDRA:goal=far
            else:goal=near
            supported=any(b!=a and any(r[b][e]['distance']<=RADIUS[typ(aa[b])]+.35 for e in legal) for b in aa)
            at_spot=dist(p,goal)<2.4
            if legal and (at_spot or supported and (self.name!='evacuate' or a!=a0)):
                continue
            if k==BANE and any(r[a][e]['distance']<1.6 for e in danger):continue
            if at_spot and a==a0:continue
            if at_spot and danger:continue
            act=toward(s,a,goal,.07)
            # Prevent per-axis movement along a line of opponent fire when an equally productive direction makes space.
            if danger and a==a0 and not at_spot:
                dirs0=dirs(s,a)
                def score(x):return -dist(x,goal)+.9*min(dist(x,xy(ee[e]))-RADIUS[typ(ee[e])] for e in danger)
                if dirs0:act=max(dirs0,key=lambda m:score(dirs0[m]))
            result[j]=act;changed[a]=[act,[round(x,1) for x in goal]]
        return result,{'rescue':a0,'point':q,'deployment':self.name,'bound':changed,'previous':log}
