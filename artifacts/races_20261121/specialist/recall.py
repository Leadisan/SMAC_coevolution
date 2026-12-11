"""Recover a separated Colossus toward an existing allied pair in a SMACv2 game."""
from itertools import combinations
from pathlib import Path
import math
import sys
sys.path.insert(0,str(Path(__file__).resolve().parent))
import blend
import giant

def support_point(units, gun):
    pairs=list(combinations(units,2))
    if not pairs:
        return units[0]['position']
    def time_to_join(pair):
        p,q=[u['position'] for u in pair]
        center=tuple((x+y)*.5 for x,y in zip(p,q))
        return math.dist(p,q)*.65+math.dist(center,gun['position'])*.45
    p,q=[u['position'] for u in min(pairs,key=time_to_join)]
    return tuple((x+y)*.5 for x,y in zip(p,q))

def stride(state,actor,point):
    pos=state['allies'][actor]['position']
    choices=[(math.dist(giant.predicted_move(state,actor,j)['destination'],point),int(j)) for j in state['movement_candidates'][actor]]
    if choices and min(choices)[0]<math.dist(pos,point)-.15:return min(choices)[1]
    return None

class TeamPolicy:
    def __init__(self,variant):
        self.variant=variant;self.base=blend.TeamPolicy('blend');self.active=set();self.spread=None;self.telemetry={}
    def act(self,payload,base):
        s=payload['state'];acts=self.base.act(payload,base);out=acts.copy();foes=s['visible_enemies']
        live={a:u for a,u in s['allies'].items() if u['alive']}
        if self.spread is None:
            self.spread=max(math.dist(l['position'],r['position']) for l in live.values() for r in live.values())>6
        if not self.spread or len(live)<3 or not foes:return out
        for a,u in live.items():
            if u['unit_type_id']!=4:continue
            peers=[v for b,v in live.items() if b!=a]
            dest=support_point(peers,u)
            nearby=sum(math.dist(u['position'],v['position'])<=6 for v in peers)
            rel=s['relations'][a]
            incoming=[e for e in foes if rel[e]['in_enemy_weapon_range']]
            if nearby>=2:self.active.discard(a)
            if not incoming or nearby>=2:continue
            if a not in self.active:
                if nearby>0 and len(incoming)<2:continue
                if math.dist(u['position'],dest)<6:continue
                self.active.add(a)
            shootable=any(r['in_weapon_range'] for r in rel.values())
            if self.variant=='recall_fire' and shootable and u['weapon_cooldown_loops']<=8:continue
            if self.variant=='recall_escort':
                for b,v in live.items():
                    if b==a or math.dist(v['position'],u['position'])<5.5:continue
                    if v['weapon_cooldown_loops']<=8 and any(r['in_weapon_range'] for r in s['relations'][b].values()):continue
                    j=stride(s,b,u['position'])
                    if j is not None:out[giant.idx(b)]=j
            j=stride(s,a,dest)
            if j is not None:out[giant.idx(a)]=j
        self.telemetry={'actors':sorted(self.active),'base':acts}
        return out
