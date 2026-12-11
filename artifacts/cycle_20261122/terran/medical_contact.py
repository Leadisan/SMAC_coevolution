"""Try the same supported three-step first-contact escape on rifles whose Medivac cannot absorb an incoming burst."""
from first_contact import TeamPolicy as Escape
from join_line import TeamPolicy as Current

class Prepared:
    def act(self,state,unused):return self.actions,self.mode

class TeamPolicy:
    def __init__(self):
        self.base=Current();self.escape=Escape();self.prepared=Prepared();self.escape.main=self.prepared;self.medical=None
    def act(self,state,defaults):
        actions,mode=self.base.act(state,defaults)
        if self.medical is None:self.medical=any(u['alive'] and u['unit_type_id']==54 for u in state['allies'].values())
        if not self.medical:return actions,mode
        visible=state.copy();visible['allies']={a:u for a,u in state['allies'].items() if u['unit_type_id']!=54}
        self.prepared.actions=actions;self.prepared.mode=mode
        return self.escape.act(visible,defaults)
