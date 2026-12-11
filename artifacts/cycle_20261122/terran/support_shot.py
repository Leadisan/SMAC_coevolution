"""First-round scheduling: allow the learned-from-trajectories affordable-shot rule only in medical lineups."""
from champ import TeamPolicy as Champion
from fire_trial import TeamPolicy as Fire
class TeamPolicy:
    def __init__(self):
        self.exec=None
    def act(self,s,default):
        if self.exec is None:
            self.exec=Fire() if any(v['alive'] and v['unit_type_id']==54 for v in s['allies'].values()) else Champion()
        return self.exec.act(s,default)
