"""Open a sector of the SC2 surround formation where the third opposing weapon arrives late."""
from cycle_policy import *
from math import sin,cos,pi
class Corridor:
    needs_base=False
    def __init__(self,name):
        self.variant=name.split('_')[1];self.base=Old('forecast');self.t=0;self.go=None;self.ttl=0;self.compact=None;self.lastpos={};self.chosen=None
    def act(self,s,unused):
        base,log=self.base.act(s,None);self.t+=1
        aa={a:u for a,u in s['allies'].items() if u['alive']};ee=s['visible_enemies'];r=s['relations'];ps=[xy(u) for u in aa.values()];cen=center(ps)
        if self.compact is None:self.compact=max(dist(p,z) for p in ps for z in ps)<=7.5
        if not self.compact or self.t>15 or len(aa)<4:return base,log
        if not ee:return base,log
        if len(ee)>=2 and self.ttl==0:
            # Compare fixed new positions; preserve a two-weapon overlap on the earliest available enemy.
            def score(angle):
                heading=(cos(angle),sin(angle));best=None
                for radius in (4.,6.,8.):
                    q=[max(1.7,min(30.3,cen[k]+radius*heading[k])) for k in (0,1)]
                    arrival=sorted(((max(0,dist(q,xy(w))-RADIUS[typ(w)])/SPEED[typ(w)],f) for f,w in ee.items()))
                    first,foe=arrival[0];third=arrival[min(2,len(arrival)-1)][0];spread3=third-first
                    if len(arrival)==2:spread3=arrival[1][0]-first
                    units=[w for f,w in ee.items() if dict((g,v) for v,g in arrival)[f]<=first+2.1];w=ee[foe]
                    risk=sum((1.45 if typ(v)==BANE else 1 if typ(v)==HYDRA else .55) for v in units)
                    allyeta=sorted(max(0,dist(xy(u),q)-RADIUS[typ(u)]*.6)/SPEED[typ(u)] for u in aa.values());ready=allyeta[2]
                    avail=sum(r[a][foe]['in_weapon_range'] is True and aa[a]['weapon_cooldown_loops']<7 for a in aa)
                    wall=min(q[0],q[1],32-q[0],32-q[1]);sco=1.35*min(spread3,7)-.8*max(0,ready-first)-.23*abs(first-3.)-.8*risk+.22*min(8,wall)+.42*avail
                    if self.variant=='sweep':sco+=.30*sum(dist(q,xy(x))-dist(cen,xy(x)) for x in ee.values())/len(ee)
                    if self.variant=='strike':sco+=1.4*(typ(w)==HYDRA)-.34*first
                    if best is None or sco>best[0]:best=(sco,q,foe)
                return best
            cand=[score(2*pi*i/16) for i in range(16)];score0,self.go,self.chosen=max(cand,key=lambda x:x[0]);self.ttl=5
        if self.go is None:return base,log
        self.ttl=max(0,self.ttl-1)
        q=self.go;e=self.chosen
        if e not in ee:e=min(ee,key=lambda f:dist(xy(ee[f]),q))
        ep=xy(ee[e]);normal=(ep[1]-q[1],q[0]-ep[0]);dn=max(.5,hypot(*normal));normal=(normal[0]/dn,normal[1]/dn)
        # Preserve the unit's side in the formation so allied collision cannot swap both sides.
        order=sorted(aa,key=lambda a:sum((xy(aa[a])[j]-cen[j])*normal[j] for j in (0,1)));m=len(order);out=base.copy();moved={}
        for ix,a in enumerate(order):
            u=aa[a];k=typ(u);p=xy(u);j=index(a);legal=[f for f in ee if r[a][f]['smac_attack_available']]
            if self.variant!='sweep' and any(ee[f]['health']<=DAMAGE[k] and u['weapon_cooldown_loops']<=6 for f in legal):continue
            other=sum(r[b][e]['distance']<=RADIUS[typ(aa[b])]+.8 for b in aa if b!=a)
            if k==BANE and min(r[a][f]['distance'] for f in ee)<3:continue
            if k==HYDRA and u['weapon_cooldown_loops']<=7 and legal and (self.variant!='sweep' or other>0):
                out[j]=attack(e) if e in legal else base[j];continue
            if k==LING and e in legal and other>=1:out[j]=attack(e);continue
            depth=1.65 if k!=HYDRA else -1.;fwd=vector(q,ep,depth);slot=(ix-(m-1)/2)*1.1;dest=[fwd[z]+slot*normal[z] for z in (0,1)]
            if dist(p,dest)<1.7:continue
            out[j]=toward(s,a,dest);moved[a]=out[j]
        return out,dict(corridor=self.variant,destination=q,foe=e,active=moved,base=log)
