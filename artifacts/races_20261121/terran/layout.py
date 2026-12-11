from glm_guard import TeamPolicy as Feedback
from policy1 import TeamPolicy as Basic,dist
from policy2 import TeamPolicy as Mark
class TeamPolicy:
    def __init__(self):
        self.inner=None
    def act(self,s,base):
        if self.inner is None:
            xy=[u['position'] for u in s['allies'].values() if u['alive']]
            if max(dist(a,b) for a in xy for b in xy)>6:
                self.inner=Mark();self.inner.preset='mark'
            else:self.inner=Basic();self.inner.mode='dodge'
        return self.inner.act(s,base)
