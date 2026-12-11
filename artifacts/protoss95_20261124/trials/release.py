"""A rejected timing gate may wait and reassess at the next eligible public observation."""
from cross import REF
from decision import BASE,HERE,child,read,slim
from dispatch import features,proposal
class TeamPolicy:
    def __init__(self,variant):
        self.raw=child(BASE);self.skill=child(REF).option
        self.plan=read(HERE/'models/cross216.json')
        assert self.plan['kind']=='action'
        self.persistent=variant=='retry_commit'
        self.committed=False;self.active_until=0;self.wait_until=0;self.step=0;self.telemetry={}
    def act(self,payload,base_actions):
        self.step+=1;st=payload['state']
        old=self.raw.act(payload,base_actions)
        new=self.skill.act(st,old)
        if self.committed or self.step<=self.active_until:
            self.telemetry={'state':'engaged','step':self.step};return new
        if self.step<=self.wait_until or new==old:
            self.telemetry={'state':'waiting','step':self.step};return old
        f=features(slim(st['allies']),slim(st['visible_enemies']),old,new,self.step)
        permission=proposal(self.plan['trees'],{REF:f},self.plan['risk'],self.plan['threshold']) is not None
        self.telemetry={'state':'test','allowed':permission,'step':self.step,'reference':REF}
        if permission:
            if self.persistent:self.committed=True
            else:
                self.active_until=self.step+2
                self.wait_until=self.active_until+1
            return new
        self.wait_until=self.step+1
        return old
