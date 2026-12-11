from champ import TeamPolicy as Champion
from fire_trial import TeamPolicy as Trial
class TeamPolicy:
    def __init__(self):
        self.champ=Champion();self.trial=Trial();self.done=False
    def act(self,s,default):
        o,mode=self.champ.act(s,default)
        if self.done:return o,mode
        t,p=self.trial.act(s,default)
        if t!=o:self.done=True;return t,'single_ready_pulse'
        return o,mode
