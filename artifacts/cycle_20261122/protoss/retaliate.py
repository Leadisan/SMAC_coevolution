"""Use inferred cooldown slack to acquire a shared manual target before the opponent's next shot."""
from public import *
from observed_shot import new_evidence
from teamwork import load
class TeamPolicy:
    def __init__(self,variant):
        self.base=load('protected_quorum').TeamPolicy('protected_quorum');self.variant=variant;self.last=None;self.inferred={};self.pending=None;self.count=0
    def act(self,payload,base):
        s=payload['state'];row=to_row(payload);us=row['allies'];fo=row['visible_enemies'];old=self.base.act(payload,base);self.telemetry={};ev=new_evidence(self.last,row);self.last=row
        step=row['step'];self.inferred.update({e:(step,a) for e,a in ev.items()})
        if self.count>=2:return old
        if self.pending:
            e,a,b,t=self.pending;k=idx(b)
            if a not in us or b not in us or e not in fo or step>t+2:self.pending=None;return old
            if legal(row,b,e):
                self.pending=None;self.count+=1;out=old.copy();out[k]=6+idx(e);self.telemetry={'kind':'commit','front':a,'actor':b,'target':e,'age':step-t,'old':old[k],'new':out[k]};return out
            self.pending=None
        offers=[]
        for e,(t,a) in self.inferred.items():
            if t!=step or a not in us or e not in fo:continue
            v=fo[e]
            if v[0]!=74:continue
            for b,w in us.items():
                if b==a or w[0]!=74 or w[4]>16:continue
                if old[idx(b)]>=6 or any(legal(row,b,k) and w[4]<=8 for k in fo):continue
                if legal(row,b,e):continue
                d=dist(v[1],w[1]);limit=s['relations'][b][e]['smac_attack_distance_limit']
                if d<=limit or d>limit+2.1:continue
                support=sum(k!=b and gap(u,v)<=.25 for k,u in us.items())
                if support<1:continue
                allowed=[]
                for m,p in tools.destinations(s,b):
                    dest=dist(v[1],p);untracked=sum(k!=e and dist(x[1],p)<=RANGE[x[0]]+RADIUS[x[0]]+RADIUS[74] and gap(x,w)>.01 for k,x in fo.items())
                    if dest>d-.5 or dest>limit+.1 or untracked:continue
                    allowed.append((dest,m))
                if not allowed:continue
                dest,m=min(allowed)
                if m==old[idx(b)]:continue
                score=2*support+.025*(160-total(v))-.45*dest-.2*(old[idx(b)]==1)
                offers.append((score,e,a,b,m,t))
        if not offers:return old
        _,e,a,b,m,t=max(offers);self.pending=(e,a,b,t);out=old.copy();out[idx(b)]=m;self.telemetry=dict(kind='acquire_during_inferred_interval',front=a,actor=b,target=e,old=old[idx(b)],new=m)
        if self.variant=='cool_pulse':self.pending=None;self.count+=1
        return out
