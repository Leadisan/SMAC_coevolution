"""Public trajectory features for estimating an enemy's current pursuit target in SC2."""
import math
class PublicTracker:
    def __init__(self):
        self.past=[];self.first={};self.prior={}
    def observe(self,allies,enemies):
        snapshot=(allies,enemies)
        if not self.past:self.initial=allies
        self.past.append(snapshot)
        feats={}
        for e,enemy in enemies.items():
            if enemy[0]==54:continue
            if e not in self.first:self.first[e]=len(self.past)-1
            candidates={a:u for a,u in allies.items() if not(u[0]==54 and enemy[0]==51)}
            if not candidates:continue
            xy=enemy[1]
            def distances(point,A):return {a:math.dist(point,(A.get(a) or u)[1]) for a,u in candidates.items()}
            ds=distances(xy,allies);md=min(ds.values())
            initial=self.past[self.first[e]];first=distances(initial[1][e][1],initial[0]);mf=min(first.values())
            spawned=distances(initial[1][e][1],self.initial);msp=min(spawned.values())
            earliest=self.past[min(1,len(self.past)-1)][0];sp1=distances(initial[1][e][1],earliest);ms1=min(sp1.values())
            for a,u in candidates.items():
                dd=ds[a];prev=self.past[max(0,len(self.past)-2)][0].get(a,u)
                features=[1,dd/10,(dd-md)/7,int(dd<=md+.2),first[a]/10,(first[a]-mf)/8,int(first[a]<=mf+.2),(spawned[a]-msp)/8,int(spawned[a]<=msp+.2),(sp1[a]-ms1)/8,int(sp1[a]<=ms1+.2),int(self.first[e]<2),int(u[2]<prev[2]),(prev[2]-u[2])/20]
                for lag in (1,2,3):
                    tt=len(self.past)-1-lag
                    if tt>=0 and e in self.past[tt][1] and a in self.past[tt][0]:
                        xp=self.past[tt][1][e][1];origin=self.past[tt][0][a][1];vx=xy[0]-xp[0];vy=xy[1]-xp[1];n=math.hypot(vx,vy)
                        if n>.20:
                            d=math.dist(xp,origin);ang=((origin[0]-xp[0])*vx+(origin[1]-xp[1])*vy)/max(.01,d*n)
                            cross=abs((origin[0]-xp[0])*vy-(origin[1]-xp[1])*vx)/max(n,.01)
                            features.extend([1,ang,math.exp(-cross),min(cross,8)/5])
                        else:features.extend([0,0,0,0])
                    else:features.extend([0,0,0,0])
                feats.setdefault(e,{})[a]=features
        return feats
