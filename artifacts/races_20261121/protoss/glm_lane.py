"""GLM development round 3: two successive stalled moves, stable non-receding foe."""
import math,sys
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parent))
from micro import previous,tools,public,idx,dist,hp
from pathing import route,DELTA
class TeamPolicy:
    def __init__(self,variant):
        self.variant=variant;self.base=previous.TeamPolicy();self.previous={};self.foe_positions={}
        self.stalled={};self.scope=None
    def act(self,payload,base_actions):
        s=payload['state'];live=public(s);foes=s['visible_enemies'];base=self.base.act(payload,base_actions)
        self.telemetry={'events':{}};orders=base.copy()
        if self.scope is None:self.scope=all(u['unit_type_id']!=4 for u in live.values()) and sum(u['unit_type_id']==74 for u in live.values())>=3
        if not self.scope:return orders
        for a,u in live.items():
            j=idx(a);pos=u['position']
            if a in self.previous:
                prev,act=self.previous[a]
                no_progress=act in DELTA and dist(prev,pos)<.5
                self.stalled[a]=self.stalled.get(a,0)+1 if no_progress else 0
            if self.stalled.get(a,0)<2 or u['unit_type_id']!=74 or not foes or base[j] not in DELTA:continue
            if u['health_lost_since_previous_decision']+u['shield_lost_since_previous_decision']>0:continue
            if any(tools.legal_shot(s,a,e) for e in foes):continue
            e=min(foes,key=lambda e:(dist(pos,foes[e]['position'])+.004*hp(foes[e])))
            old=self.foe_positions.get(e)
            recedes=old is not None and dist(pos,foes[e]['position'])-dist(pos,old)>.25
            if s['relations'][a][e]['in_weapon_range'] and u['weapon_cooldown_loops']<=8 and not recedes:
                orders[j]=1
            else:orders[j]=route(s,a,e,{},base[j],self.variant)
            if orders[j]!=base[j]:self.telemetry['events'][a]=dict(original=base[j],action=orders[j],foe=e,stalled=self.stalled[a],retreat_visible=recedes,ready=u['weapon_cooldown_loops']<=8)
        self.previous={a:(u['position'],orders[idx(a)]) for a,u in live.items()};self.foe_positions={e:u['position'] for e,u in foes.items()}
        return orders
