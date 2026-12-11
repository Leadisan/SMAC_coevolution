"""At the first endgame substitution, protect a low-health escape if one visible enemy volley could kill it."""
from public import *
from teamwork import load
class Submitted:
    def act(self,payload,base):return self.orders
class TeamPolicy:
    def __init__(self,variant):
        self.tactics=load('bounded_team').Opening();self.duel=load('last_team').TeamPolicy('duel_team');self.input=Submitted();self.duel.base=self.input;self.decision=None
    def act(self,payload,base):
        old=self.tactics.act(payload,base);row=to_row(payload);us=row['allies'];fo=row['visible_enemies']
        self.telemetry={'upper':self.tactics.telemetry}
        if self.decision is False:return old
        self.input.orders=old;out=self.duel.act(payload,base);self.telemetry['duel']=self.duel.telemetry
        if out==old or self.decision is True:return out
        reason=[]
        for a,u in us.items():
            i=idx(a)
            if old[i] not in DELTA or out[i]<6 or old[i]==out[i]:continue
            target=f'e{out[i]-6}';close={e:v for e,v in fo.items() if gap(v,u)<=.3}
            if not close or total(fo[target])<=damage(u,fo[target]):continue
            incoming=sum(damage(v,u) for v in close.values())
            dx,dy=DELTA[old[i]];p=(u[1][0]+dx*SPEED[u[0]],u[1][1]+dy*SPEED[u[0]])
            away=sum(dist(p,v[1])-dist(u[1],v[1]) for v in close.values())/len(close)
            if total(u)<=incoming and away>.25:reason.append({'actor':a,'hp':total(u),'one_volley_upper':incoming,'separation_gain':away})
        self.decision=not reason;self.telemetry['decision']=self.decision;self.telemetry['protect_escape']=reason
        return out if self.decision else old
