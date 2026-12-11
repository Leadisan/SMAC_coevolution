"""For a compact double-healer Marauder battery, enter coordinated order range; otherwise use the injured-rifle guard."""
from safety_fire import TeamPolicy as Safe
from crossfire import TeamPolicy as Focus
from math import dist
class TeamPolicy:
    def __init__(self):
        self.inner=None
    def act(self,s,d):
        if self.inner is None:
            units=[v for v in s['allies'].values() if v['alive']];positions=[v['position'] for v in units];ids=[v['unit_type_id'] for v in units]
            self.pick='focus' if ids.count(54)>=2 and 48 not in ids and max(dist(a,b) for a in positions for b in positions)<=6 else 'guard'
            self.inner=Focus() if self.pick=='focus' else Safe()
        o,mode=self.inner.act(s,d);return o,self.pick+'/'+mode
