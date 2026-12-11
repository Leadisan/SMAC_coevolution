"""Select joint SC2 weapons to prevent expected enemy shots inside a three-volley horizon."""
from public import *
from teamwork import load
from itertools import combinations
HORIZON=6

def relevant_target(row,a,cmd):
    u=row['allies'][a];fo=row['visible_enemies'];e=f'e{cmd-6}'
    if e in fo and legal(row,a,e):return e
    if cmd==1:
        direct=[e for e,v in fo.items() if gap(u,v)<=.001]
        if direct:return min(direct,key=lambda e:dist(u[1],fo[e][1]))
    return None

def score(row,assignment):
    """Same geometry on each alternative; repeated own damage counts stop after enemy elimination."""
    us=row['allies'];fo=row['visible_enemies'];end={e:total(v) for e,v in fo.items()};alive={}
    for e,v in fo.items():
        current=[w for w in us.values() if gap(v,w)<=.35]
        if not current:alive[e]=0.;continue
        victim=min(current,key=lambda w:dist(v[1],w[1]))
        d=damage(v,victim)*(8/PERIOD[v[0]])
        if v[0]==4:d*=1+min(.7,.14*(len(current)-1))
        alive[e]=d*(1+.28*(total(victim)<90))
    prevented=0.;effective=0.
    rounds={a:max(0,int(math.ceil((u[4]-8)/8))) for a,u in us.items()}
    for t in range(HORIZON):
        for a,e in assignment.items():
            if e is None or rounds[a]>t or end[e]<=0:continue
            dmg=damage(us[a],fo[e]);limit=min(end[e],dmg);effective+=limit;end[e]-=limit
            rounds[a]+=max(1,round(PERIOD[us[a][0]]/8))
        for e,h in end.items():
            if h<=0:prevented+=alive[e]
    return prevented,effective,sum(h<=0 for h in end.values())

def propose(row,old,style):
    us=row['allies'];fo=row['visible_enemies'];base={a:relevant_target(row,a,old[idx(a)]) for a in us}
    if len(fo)<2 or sum(e is not None for e in base.values())<2:return None
    start=score(row,base);best=None
    for e,v in fo.items():
        if not any(gap(v,w)<=.35 for w in us.values()):continue
        # Preserve travel, retreat and freshly hurt units' own shooting decision; bind only other weapons already in contact.
        pool=[a for a,u in us.items() if base[a] is not None and base[a]!=e and legal(row,a,e) and u[4]<=15 and old[idx(a)]>=6]
        for n in range(1,min(3,len(pool))+1):
            for members in combinations(pool,n):
                trial={**base,**dict.fromkeys(members,e)}
                if sum(k==e for k in trial.values())<2:continue
                now=score(row,trial);saved=now[0]-start[0];eta=now[1]-start[1];delta=now[2]-start[2]
                if delta<0 or saved<6 or (eta<-15 if style=='turn_focus' else eta<-5):continue
                value=saved+.23*eta+4*delta-1.4*n
                if value>5 and (best is None or value>best[0]):best=(value,e,members,round(saved,2),round(eta,2),delta)
    return best

class TeamPolicy:
    def __init__(self,variant):
        self.base=load('protected_quorum').TeamPolicy('protected_quorum');self.variant=variant;self.active=None;self.spent=0
    def act(self,payload,base):
        old=self.base.act(payload,base);r=to_row(payload);self.telemetry={};step=r['step']
        if self.active:
            e,group,until=self.active
            if step>until or e not in r['visible_enemies']:self.active=None
            else:
                out=old.copy()
                for a in group:
                    if a in r['allies'] and legal(r,a,e) and old[idx(a)]>=6:out[idx(a)]=6+idx(e)
                self.telemetry={'event':'continue_focus','target':e,'actors':list(group)};return out
        if self.spent>=3:return old
        best=propose(r,old,self.variant)
        if not best:return old
        _,e,group,benefit,change,k=best;self.spent+=1;self.active=(e,group,step+(2 if self.variant=='turn_focus' else 0))
        out=old.copy()
        for a in group:out[idx(a)]=6+idx(e)
        self.telemetry={'event':'replace_target','target':e,'actors':list(group),'predicted_incoming_saved':benefit,'predicted_damage_change':change,'predicted_extra_removals':k}
        return out
