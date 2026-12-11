"""Use actual current target assignments to decide whether to release one moving Stalker's ready shot."""
from public import *
from teamwork import load
class TeamPolicy:
    def __init__(self,variant):
        self.variant=variant;self.clock=load('fire_choices');self.base=expanded_switch.TeamPolicy('expanded_switch');self.done=False
    def act(self,payload,base):
        old=self.base.act(payload,base);self.telemetry={};s=payload['state']
        if self.done:return old
        row=to_row(payload);child=self.base.child;protected=getattr(getattr(child,'cover',None),'telemetry',{}).get('events',{})
        excluded=set(protected)|{a for a,u in public(s).items() if u['health_lost_since_previous_decision']+u['shield_lost_since_previous_decision']>=12}
        op=self.clock.offer(row,old,'pair_release',excluded)
        if not op:return old
        _,a,e,c,f=op
        if self.variant=='quorum_first':self.done=True
        if f['targeted']<2:return old
        self.done=True;out=old.copy();out[idx(a)]=c;self.telemetry={'chosen':a,'target':e,'new':c,'old':old[idx(a)],'features':f};return out
