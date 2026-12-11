"""2×2 development comparison: medical-team support routing and affordable first shot."""
from champ import TeamPolicy as Champion
from support_shot import TeamPolicy as K1
from role_trial import TeamPolicy as P1
class TeamPolicy:
    def __init__(self):
        self.base=Champion();self.fire=K1();self.cover=P1()
    def act(self,s,d):
        original,_=self.base.act(s,d);safe,mode=self.fire.act(s,d);covered,cover_mode=self.cover.act(s,d)
        for i,(old,move) in enumerate(zip(original,covered)):
            if old!=move and safe[i]==old:
                safe[i]=move;mode=cover_mode
        return safe,mode
