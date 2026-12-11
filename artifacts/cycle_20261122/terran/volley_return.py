"""Apply estimated exchange value to existing shots in either compact or dispersed ground-only teams."""
from deny_return import TeamPolicy as GroundVolley

class TeamPolicy(GroundVolley):
    def act(self, state, actions):
        if self.eligible is None:
            self.eligible = all(u['unit_type_id']!=54 for u in state['allies'].values() if u['alive'])
        return super().act(state, actions)
