"""Apply pursuit forecasts to a hurt patient in a supported compact group with a Medivac."""
from champ import TeamPolicy as Champion
from compact_risk import TeamPolicy as Risk
from policy1 import idx,damage
class TeamPolicy:
    def __init__(self):
        self.base=Champion();self.alternate=Risk();self.used={}
    def act(self,s,defact):
        original,mode=self.base.act(s,defact);alternate,_=self.alternate.act(s,defact)
        own={a:u for a,u in s['allies'].items() if u['alive']};g={a:u for a,u in own.items() if u['unit_type_id']!=54}
        if len(own)==len(g):return original,mode
        for a,u in g.items():
            if u['health_lost_since_previous_decision']>0:self.used[a]=3
            if self.used.get(a,0)<=0:continue
            self.used[a]-=1
            if u['health']>.91*u['max_health']:continue
            if original[idx(a)]!=alternate[idx(a)]:original[idx(a)]=alternate[idx(a)];mode='medical_pursuit_'+a
        return original,mode
