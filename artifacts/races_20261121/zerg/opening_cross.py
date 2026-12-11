"""Cross explicitly allocated upper muster plans with the same old or upgraded lower execution."""
from candidate import *
from coord import Policy as Base
from intercept import Policy as Screen
from forecast import Policy as Forecaster
from dispatch import Router
class Upper:
    needs_base=False
    def __init__(self,name):self.name=name;self.skill=None;self.choice=None
    def act(self,s,old):
        if self.skill is None:
            from policy import make_policy
            ps=[xy(v) for v in s['allies'].values() if v['alive']];spread=max(dist(p,q) for p in ps for q in ps)>6
            if self.name=='native':self.choice='camp' if spread else 'native'
            elif self.name=='wing':self.choice='farwall' if spread else 'wing4'
            elif self.name=='depth':self.choice='ring' if spread else 'camp'
            self.skill=make_policy(self.choice)
        acts,tags=self.skill.act(s,old);return acts,dict(subpolicy=self.choice,actors=tags)
class Policy:
    needs_base=False
    def __init__(self,arm):
        lower,name=arm.split('_',1);upper=Upper(name)
        if lower=='opening':self.policy=upper
        else:
            self.policy=Screen('screen_snipe');self.policy.base.base=upper
    def act(self,s,old):return self.policy.act(s,old)
