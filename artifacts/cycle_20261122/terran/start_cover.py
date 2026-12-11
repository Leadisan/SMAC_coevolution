"""At first observable action difference, decide once whether to start the complete bounded cover escape."""
from join_line import TeamPolicy as Baseline
from first_contact import TeamPolicy as Ground
from medical_contact import TeamPolicy as Medical
from policy1 import idx

class TeamPolicy:
    def __init__(self):
        self.control=Baseline();self.candidate=None;self.chosen=None
    def act(self,state,default):
        if self.chosen:return self.chosen.act(state,default)
        if self.candidate is None:
            self.candidate=Medical() if any(u['alive'] and u['unit_type_id']==54 for u in state['allies'].values()) else Ground()
        original,old=self.control.act(state,default.copy());other,new=self.candidate.act(state,default.copy())
        if original==other:return original,old
        assert new.startswith('first_contact_cover_'),new
        a=new.removeprefix('first_contact_cover_');u=state['allies'][a]
        legal=any(v['unit_type_id']!=54 and state['relations'][a][e]['smac_attack_available'] for e,v in state['visible_enemies'].items())
        preserve=u['weapon_cooldown_loops']<=8 and legal
        self.chosen=self.control if preserve else self.candidate
        return (original,'cover_start_keep_'+a) if preserve else (other,'cover_start_commit_'+a)
