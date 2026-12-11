"""Condition a change of upper plan on dispersed public spawn; keep the previously validated compact plan."""
from intercept import Policy as Screen
from candidate import xy,dist
class Upper:
    needs_base=False
    def __init__(self):self.actor=None;self.name=None
    def act(self,s,old):
        if self.actor is None:
            from policy import make_policy
            ps=[xy(v) for v in s['allies'].values() if v['alive']]
            self.name='farwall' if max(dist(p,q) for p in ps for q in ps)>6 else 'hydra'
            self.actor=make_policy(self.name)
        acts,tags=self.actor.act(s,old);return acts,{'subpolicy':self.name,'actors':tags}
class Policy:
    needs_base=False
    def __init__(self,arm):
        if arm=='split_old':self.actor=Upper()
        else:
            self.actor=Screen('screen_snipe');self.actor.base.base=Upper()
    def act(self,s,old):return self.actor.act(s,old)
