"""Choose and sustain a one-sided transit on mirrored openings, then release the unit group to forecast."""
from cycle_policy import *
class March:
    needs_base=False
    def __init__(self,name):
        self.kind=name.split('_')[1];self.base=Old('forecast');self.t=0;self.active=None;self.point=None;self.axis=None
    def act(self,s,old):
        out,log=self.base.act(s,None);self.t+=1;aa={a:u for a,u in s['allies'].items() if u['alive']};ee=s['visible_enemies'];ps=[xy(v) for v in aa.values()];c=center(ps);r=s['relations']
        if self.active is None:
            self.active=max(dist(x,y) for x in ps for y in ps)>7.5
            side=1 if c[0]<16 else -1
            # Propose two full-team destinations, protecting the slowest unit that can actually join the next group.
            xs=sorted(x[0] for x in ps);ys=sorted(x[1] for x in ps)
            dest=[]
            for y,direction in [(min(29.5,ys[-1]+1.1),1),(max(2.5,ys[0]-1.1),-1)]:
                x=(3. if side==1 else 29.) if self.kind=='sweep' else (xs[1] if side==1 else xs[-2])
                pt=[x,y];times=sorted(dist(pt,xy(v))/SPEED[typ(v)] for v in aa.values());foed=min((dist(pt,xy(v))-RADIUS[typ(v)] for v in ee.values()),default=10)
                value=.33*times[1]+.61*times[2]+.75*times[3]+.18*times[4]-.36*min(10,foed)
                dest.append((value,pt,direction))
            _,self.point,self.axis=min(dest);self.side=side
        if not self.active:return out,log
        p=self.point;ns=sum(dist(p,x)<4.5 for x in ps)
        if ns>=min(4,len(aa)) and self.t>=5 or self.t>23 or len(aa)<=3:
            self.active=False;return out,log
        for a,u in aa.items():
            pos=xy(u);k=typ(u);i=index(a);legal=[e for e in ee if r[a][e]['smac_attack_available']]
            # Baneling can still finish a contact explosion while moving.
            if k==BANE and any(r[a][e]['distance']<1.35 for e in legal):continue
            if self.kind=='volley' and k==HYDRA and u['weapon_cooldown_loops']<=5 and legal and sum(other!=a and any(r[other][e]['smac_attack_available'] for e in legal) for other in aa)>=2:continue
            if dist(pos,p)<3.2:
                if legal:continue
                if self.kind=='sweep' and ns>=2 and len(aa)>3:continue
                out[i]=1;continue
            opts=dirs(s,a)
            if not opts:continue
            # Reserve lateral separation for Hydralisks; the whole group commits to one traveling direction.
            station=p.copy()
            if k==HYDRA:station[0]-=self.side*1.0
            else:station[0]+=self.side*1.0
            def cost(q):
                heading=min((dist(q,xy(v))-RADIUS[typ(v)] for v in ee.values()),default=3)
                return dist(q,station)-(.5 if self.kind=='sweep' else .18)*min(2,heading)+.3*sum(dist(q,xy(v))<.9 for b,v in aa.items() if b!=a)
            h=min(opts,key=lambda m:cost(opts[m]));out[i]=h if cost(opts[h])<cost(pos)-.03 else 1
        return out,dict(march=self.kind,to=p,stage=self.t,collected=ns)
