"""Let exposed medical-team rifles use the pursuit-aware no-medical firing-line controller while Medivacs keep their own assignments."""
from support_shot import TeamPolicy as Support
from compact_risk import TeamPolicy as Risk
from policy1 import idx,dist
class TeamPolicy:
    def __init__(self):
        self.base=Support();self.risk=Risk();self.hot={};self.variant='exposed'
    def act(self,s,base):
        before,phase=self.base.act(s,base);other,_=self.risk.act(s,base)
        own={a:u for a,u in s['allies'].items() if u['alive']}
        med=[a for a,u in own.items() if u['unit_type_id']==54]
        if not med:return before,phase
        for a,u in own.items():
            i=idx(a)
            if a in med or before[i]==other[i]:continue
            if u['health_lost_since_previous_decision']>0:self.hot[a]=3
            else:self.hot[a]=max(0,self.hot.get(a,0)-1)
            active=any(before[idx(b)]==6+i for b in med)
            distance=min(dist(u['position'],own[b]['position']) for b in med)
            if self.variant=='exposed' and (active or self.hot[a]==0 or distance<=4.8):continue
            if u['weapon_cooldown_loops']<=5 and before[i]>=6:continue
            before[i]=other[i];phase='field_pursuit_'+a
        return before,phase
