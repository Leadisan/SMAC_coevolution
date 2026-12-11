"""Give a scattered team travel time before its first joint engagement."""
import importlib.util
import math
from pathlib import Path

OLD=Path(__file__).resolve().parents[1]/'team_tactics_20261119'
def load(name):
    spec=importlib.util.spec_from_file_location('old_depth_'+name,OLD/(name+'.py'))
    module=importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module

split=load('split_muster')
staged=load('staged')

class RearOpening(staged.Opening):
    def __init__(self,variant):
        super().__init__('rally_volley')
        self.depth_variant=variant

    def initial_orders(self,state,allies):
        super().initial_orders(state,allies)
        if self.phase!='muster':
            return
        old_x,old_y=self.anchor
        center=state.get('search_location') or (16.,16.)
        toward=1 if old_x<=center[0] else -1
        # The map boundary and allied positions are public. Withdrawing well
        # past the median slows first contact and reduces the area to defend.
        back_x=2.75 if toward==1 else 29.25
        y=old_y
        if self.depth_variant=='wing_muster':
            # Choose one wing where at least three allies can assemble early.
            # Also charge for the travel time of the two remaining teammates.
            ys=[float(u['position'][1]) for u in allies.values()]
            anchors=[(back_x,max(3.,min(29.,ay))) for ay in [*ys,old_y]]
            def travel(point):
                ds=sorted(math.dist(u['position'],point) for u in allies.values())
                return ds[2]+.4*ds[-1]+.15*sum(ds[:2])
            _,y=min(anchors,key=travel)
        self.anchor=(back_x,y)
        for a,(x0,y0) in self.slots.items():
            self.slots[a]=(max(1.,min(31.,x0+back_x-old_x)),max(1.,min(31.,y0+y-old_y)))

class TeamPolicy:
    def __init__(self,variant):
        if variant not in ('deep_muster','wing_muster'):
            raise ValueError(variant)
        self.variant=variant
        self.phase=None
        self.controller=None
        self.telemetry={}

    def act(self,payload,base_actions):
        if self.controller is None:
            ps=[u['position'] for u in payload['state']['allies'].values() if u['alive']]
            scattered=any(math.dist(a,b)>6 for i,a in enumerate(ps) for b in ps[i+1:])
            if scattered:
                self.controller=staged.TeamPolicy('muster_contact')
                self.controller.muster=RearOpening(self.variant)
            else:
                self.controller=split.TeamPolicy('split_muster')
            self.telemetry['opening']=self.variant if scattered else 'incumbent'
        return self.controller.act(payload,base_actions)
