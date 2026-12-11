"""Add the learned cover release to the newer Protoss full-team deployment."""
from pathlib import Path
import sys
HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(HERE))
import blend
PROTOSS=HERE.parent/'protoss'
sys.path.insert(0,str(PROTOSS))
import anchor
from micro import public
class TeamPolicy:
    def __init__(self,variant):
        self.base=blend.TeamPolicy('blend');self.cover=anchor.TeamPolicy('tether')
        self.released=None;self.telemetry={}
    def act(self,payload,base_actions):
        s=payload['state'];orders=self.base.act(payload,base_actions)
        if self.released is False:return orders
        live=public(s);self.cover.track.update(s);self.cover.telemetry={'events':{}}
        alt=orders.copy();self.cover.tether(s,live,s['visible_enemies'],alt)
        if self.released is None and alt!=orders:
            self.released=any(u['unit_type_id']==4 for u in live.values())
        self.telemetry={'released':self.released,'changed':bool(self.released and alt!=orders),'events':self.cover.telemetry['events']}
        return alt if self.released else orders
