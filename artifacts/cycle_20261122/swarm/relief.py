"""Make one idle teammate bridge a credible fire-support gap. The protected unit keeps its incumbent order."""
from candidate import index,attack,typ,xy,dirs,HYDRA,BANE,LING
from forecast import Policy as Forecast
from math import dist,ceil
R={HYDRA:5.85,LING:1.0,BANE:1.1}
SPD={HYDRA:1.12,LING:1.48,BANE:1.23}
DAMAGE={HYDRA:12,LING:5,BANE:28}
class Controller:
    needs_base=False
    def __init__(self,name):
        self.mode=name.removeprefix('relief_');self.old=Forecast('forecast');self.previous={};self.age=0;self.held={};self.last_harm={}
    def act(self,s,_):
        base,log=self.old.act(s,None);self.age+=1
        al={a:v for a,v in s['allies'].items() if v['alive']};en=s['visible_enemies'];now={e:xy(v) for e,v in en.items()}
        velocity={e:[max(-1.6,min(1.6,u-w)) for u,w in zip(q,self.previous.get(e,q))] for e,q in now.items()};self.previous=now
        if not en or len(al)<2:return base,log
        considered=[]
        for a,v in al.items():
            hurt=v.get('health_lost_since_previous_decision') or 0
            if hurt>1:self.last_harm[a]=self.age
            p=xy(v);near=[];projected_damage=0
            for e,w in en.items():
                q=now[e];closing=dist(p,q)-dist(p,[q[i]+velocity[e][i] for i in (0,1)])
                d=dist(p,q)-R[typ(w)]
                if d<.55 or (closing>.32 and d<2.6):
                    near.append((e,d,closing));projected_damage+=DAMAGE[typ(w)]/(1.35 if typ(w)==BANE else 2.)
            if not near or (self.age-self.last_harm.get(a,-10)>1 and all(z[2]<.32 for z in near)):continue
            time_alive=v['health']/max(hurt,.65*projected_damage,1)
            for e,gap,closing in near:
                w=en[e];q=now[e];vxy=velocity[e]
                # The estimate uses only the past visible movement and changes in the protected actor's health.
                intercept=[max(1,min(31,q[i]+vxy[i]*1.4)) for i in (0,1)]
                eligible=[b for b,t in al.items() if b!=a and dist(xy(t),q)<=R[typ(t)]+.25]
                if len(eligible)>=2:continue
                for b,t in al.items():
                    if a==b or typ(t)==BANE:continue
                    j=index(b);old=base[j];br=s['relations'][b];bp=xy(t);k=typ(t)
                    # Preserve a current, usable shot, including native autoattack under Stop.
                    if old>=6 or old==1 and any(r['distance']<=R[k]+.05 for r in br.values()):continue
                    endpoints=dirs(s,b);initial=dist(bp,intercept)-R[k]
                    eta=max(0.,initial)/SPD[k]
                    if eta>min(5,time_alive+1.25):continue
                    if br[e]['smac_attack_available']:act=attack(e);improvement=1.0;finish=0.
                    elif dist(bp,q)<=R[k]+.02 and (t['weapon_cooldown_loops'] or 0)<=8:
                        act=1;improvement=.92;finish=.3
                    elif endpoints:
                        act=min(endpoints,key=lambda i:dist(endpoints[i],intercept))
                        qnew=endpoints[act];qold=endpoints.get(old,bp)
                        improvement=(dist(qold,intercept)-dist(qnew,intercept))/SPD[k]
                        if improvement<.5:continue
                        finish=eta
                    else:continue
                    if old==act:continue
                    local_danger=sum(1 for f,l in en.items() if dist(endpoints.get(act,bp),xy(l))<=R[typ(l)]+.2)
                    if local_danger>=2 and t['health']<.65*t['max_health']:continue
                    score=improvement+1.3*(not eligible)+.65*(typ(v)==HYDRA)+.5*(hurt>0)-.22*finish+.15*len(near)-.12*local_danger
                    considered.append((score,a,b,e,act,round(eta,2),round(time_alive,2)))
        if not considered:return base,log
        score,a,b,e,act,eta,life=max(considered)
        if score<1.3 or self.mode=='first' and self.held or self.mode=='pair' and len(al)>3:return base,log
        if self.mode=='commit':
            if ((a,e) in self.held and self.age-self.held[a,e]>4) or (self.held and (a,e) not in self.held):return base,log
        if (a,e) not in self.held:self.held[a,e]=self.age
        orders=base.copy();orders[index(b)]=act
        return orders,dict(protected=a,support=b,target=e,estimated_arrival=eta,estimated_survival=life,old=base)
