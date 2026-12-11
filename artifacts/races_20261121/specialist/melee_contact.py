"""Let a Zealot finish its existing approach with the original SC2 acquisition command."""
from pathlib import Path
import math
import sys
sys.path.insert(0,str(Path(__file__).resolve().parent))
import blend,giant
class TeamPolicy:
    def __init__(self,variant):
        self.base=blend.TeamPolicy('blend');self.variant=variant;self.used=set();self.telemetry={}
    def act(self,payload,base):
        s=payload['state'];order=self.base.act(payload,base);out=order.copy();foes=s['visible_enemies'];events=[]
        for a,u in s['allies'].items():
            if not u['alive'] or u['unit_type_id']!=73 or not foes:continue
            i=giant.idx(a);move=order[i];rel=s['relations'][a]
            if move not in (2,3,4,5) or any(v['smac_attack_available'] for v in rel.values()):continue
            choices=sorted((v['distance'],e) for e,v in rel.items());d,e=choices[0]
            if self.variant=='melee_clear' and (len(choices)>1 and choices[1][0]<d+1.):continue
            if self.variant=='melee_once' and a in self.used:continue
            if d>5.5:continue
            dest=giant.predicted_move(s,a,move)['destination'];after=math.dist(dest,foes[e]['position'])
            if after>=d-.35:continue
            # A stopped unit can acquire and follow diagonally between decision ticks.
            # Only intervene on an existing approach and relinquish as soon as its mask opens.
            events.append([a,e,move,d]);out[i]=1;self.used.add(a)
        self.telemetry={'auto_contact':events,'base':order};return out
