"""Keep the same bound movers and directions, and let the original team play the first beat."""
from decision import child
class TeamPolicy:
    def __init__(self,variant):
        self.inc=child('shot_history_safe');self.proposal=child('acquire_cover');self.delay={};self.age=0;self.telemetry={}
    def act(self,payload,base):
        self.age+=1;old=self.inc.act(payload,base.copy());out=list(old);s=payload['state']
        if self.age==1:
            next_actions=self.proposal.act(payload,base.copy())
            self.delay={i:cmd for i,cmd in enumerate(next_actions) if cmd!=old[i] and 2<=cmd<=5}
        if self.age==2:
            for i,cmd in self.delay.items():
                k='u'+str(i)
                if s['allies'][k]['alive'] and str(cmd) in s['movement_candidates'][k]:out[i]=cmd
        self.telemetry={'phase':self.age,'bound':self.delay if self.age<=2 else {},'changed':[i for i in range(5) if out[i]!=old[i]]}
        return out
