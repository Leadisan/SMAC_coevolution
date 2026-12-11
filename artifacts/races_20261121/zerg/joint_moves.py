"""Control how many agents may change their joint action at the same decision."""
from intercept import Policy as Screen
class Policy:
    needs_base=False
    def __init__(self,arm):
        self.skill=Screen('screen_snipe')
        k=2 if arm=='multi2' else 3
        # Keep the frozen opponent assumptions, horizon and gain threshold.
        self.skill.base.conf=(4,k,2,6,0)
    def act(self,state,orders):return self.skill.act(state,orders)
