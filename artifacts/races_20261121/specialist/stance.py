"""Colossus fire at the physical range boundary or continue ordinary orders."""
import math
from collections import Counter
from pathlib import Path
import sys
sys.path.insert(0,str(Path(__file__).resolve().parent))
import giant

def choose(state,orders,variant,last):
    foes=state['visible_enemies']
    if not foes:return orders
    live={a:u for a,u in state['allies'].items() if u['alive']}
    if not any(u['unit_type_id']==4 for u in live.values()):return orders
    out=giant.modify(state,orders,'hunter') if variant.startswith('hunt_') else orders.copy()
    flavor=variant.removeprefix('hunt_')
    for a,unit in live.items():
        if unit['unit_type_id']!=4:continue
        rel=state['relations'][a];i=giant.idx(a);cd=unit['weapon_cooldown_loops'];src=unit['position']
        moves={int(j):giant.predicted_move(state,a,j)['destination'] for j in state['movement_candidates'][a]}
        target=min(foes,key=lambda e:rel[e]['distance'])
        touching=[e for e in foes if rel[e]['in_weapon_range']]
        direct=[e for e in touching if rel[e]['smac_attack_available']]
        if flavor=='duel' and (len(live)>2 or not any(v['unit_type_id']==4 for v in foes.values())):continue
        if direct:
            if flavor in ('advance','favor') and cd<=8:
                big=[e for e in direct if foes[e]['unit_type_id']==4]
                old='e'+str(out[i]-6) if out[i]>=6 else None
                if big and not(old in direct and giant.hp(foes[old])<=30):
                    out[i]=giant.shot(min(big,key=lambda e:giant.hp(foes[e])))
            elif flavor=='anchor' and cd<=8:out[i]=1
        elif cd<=8:
            e=target;dst=foes[e]['position'];gap=rel[e]['distance']
            horizon=7+unit['radius']+foes[e]['radius']
            pred=(math.dist(src,last[e])-gap) if e in last else 0.
            if touching or (pred>.15 and gap-horizon<min(1.6,pred*1.2)):
                out[i]=1
        if flavor in ('advance','favor','anchor') or cd<=8 or not moves:continue
        # The slow game weapon can move during cooldown. Preserve its next native acquisition.
        melee=[e for e in foes if foes[e]['unit_type_id']==73]
        if not melee and any(v['unit_type_id']==4 for v in foes.values()) and flavor=='duel':
            # Attack in native range via SC2's auto-acquire and run toward SMAC command
            # range if we can be ready while the opponent has to follow.
            continue
        def score(point):
            separation=min((math.dist(point,foes[e]['position']) for e in melee),default=9.)
            danger=sum(math.dist(point,v['position'])<=({73:.1,74:6.,4:7.}[v['unit_type_id']]+unit['radius']+v['radius']+.15) for v in foes.values())
            support=min((math.dist(point,h['position']) for k,h in live.items() if k!=a),default=0)
            return (min(5.,separation)-danger*.48-max(0.,support-5)*.25)
        opts=[(score(p),j) for j,p in moves.items() if any(math.dist(p,v['position'])<=7+unit['radius']+v['radius']-.25 for v in foes.values())]
        if opts and max(opts)[0]>score(src)+.2:out[i]=max(opts)[1]
    return out

class TeamPolicy:
    def __init__(self,variant):
        self.base=giant.Incumbent();self.variant=variant;self.last={};self.telemetry={}
    def act(self,payload,base_actions):
        s=payload['state'];before=self.base.act(payload,base_actions)
        out=choose(s,before,self.variant,self.last)
        self.last={e:f['position'] for e,f in s['visible_enemies'].items()}
        self.telemetry={'base':before}
        return out
