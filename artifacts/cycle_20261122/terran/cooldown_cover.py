"""Preserve a ready manual shot before a bounded, supported first-contact escape."""
from join_line import TeamPolicy as Baseline
from first_contact import TeamPolicy as Ground
from medical_contact import TeamPolicy as Medical
from policy1 import idx

class TeamPolicy:
    def __init__(self):
        self.control=Baseline();self.test=None
    def act(self,s,default):
        if self.test is None:self.test=Medical() if any(u['alive'] and u['unit_type_id']==54 for u in s['allies'].values()) else Ground()
        old,mode=self.control.act(s,default.copy());new,other=self.test.act(s,default.copy())
        if not other.startswith('first_contact_cover_'):return new,other
        a=other.removeprefix('first_contact_cover_');u=s['allies'][a]
        legal=[e for e,v in s['visible_enemies'].items() if v['unit_type_id']!=54 and s['relations'][a][e]['smac_attack_available']]
        if u['weapon_cooldown_loops']<=8 and legal:
            new[idx(a)]=old[idx(a)];return new,'preserve_ready_before_escape_'+a
        return new,other
