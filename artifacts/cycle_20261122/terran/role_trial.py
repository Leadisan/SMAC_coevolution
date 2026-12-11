"""Support is allowed in a medical roster when another rifle is taking the enemy approach."""
from champ import TeamPolicy as Champion
from intercept import TeamPolicy as Intercept
from policy1 import dist,idx
class TeamPolicy:
    def __init__(self):
        self.base=Champion();self.alternate=Intercept();self.mode='reach'
    def act(self,s,default):
        a,mode=self.base.act(s,default)
        branch,branch_mode=self.alternate.act(s,default)
        friends={k:v for k,v in s['allies'].items() if v['alive']}
        foes={e:v for e,v in s['visible_enemies'].items() if v['unit_type_id']!=54}
        guns={k:v for k,v in friends.items() if v['unit_type_id']!=54}
        if len(friends)==len(guns) or not foes or len(guns)<2:return a,mode
        can_hit={k:[e for e in foes if s['relations'][k][e]['smac_attack_available']] for k in guns}
        for k,u in guns.items():
            i=idx(k)
            if branch[i]==a[i] or can_hit[k] or u['health_lost_since_previous_decision']>0:continue
            if max((v['health_lost_since_previous_decision'] for b,v in guns.items() if b!=k),default=0)<=0:continue
            if branch[i] in (2,3,4,5):a[i]=branch[i];mode='medical_rifle_support'
        return a,mode
