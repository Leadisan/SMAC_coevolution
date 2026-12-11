"""Coordinate independent native-tested skills; pre-contact guard and intercept only supplement the rollout."""
from intercept import Policy as Screen
from timing import Policy as Timing
class Policy:
    needs_base=False
    def __init__(self,arm):
        self.actor=Screen('screen_snipe' if arm=='layer_snipe' else 'screen_only')
        self.actor.base=Timing('time4')
    def act(self,state,orders):return self.actor.act(state,orders)
