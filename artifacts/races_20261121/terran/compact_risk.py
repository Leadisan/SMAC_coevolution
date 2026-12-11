"""Apply a learned threat assignment to a clustered opening after identifying its layout."""
from intercept import TeamPolicy as Previous
class TeamPolicy(Previous):
    def act(self,s,base):
        decision=super().act(s,base)
        inner=self.inner.inner.original
        if inner.t==1 and not inner.spread:
            inner.spread=True
        return decision
