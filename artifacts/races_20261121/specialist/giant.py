"""SC2 Protoss game controller layered on the frozen four-unit policy."""
import math
from pathlib import Path
import sys
HERE=Path(__file__).resolve().parent
ROOT=HERE.parents[2]
sys.path.insert(0,str(ROOT/'artifacts/curriculum_20261120/deployment'))
from four_unit import TeamPolicy as Incumbent
sys.path.insert(0,str(ROOT/'SMAC_skills/skills'))
from current.skills.movement_scoring import predicted_move

def idx(x):return int(x[1:])
def shot(e):return 6+idx(e)
def hp(u):return u['health']+u['shield']

def modify(state, orders, variant):
    foes=state['visible_enemies']
    live={a:u for a,u in state['allies'].items() if u['alive']}
    if not foes or not any(u['unit_type_id']==4 for u in live.values()):return orders
    big=[e for e,v in foes.items() if v['unit_type_id']==4]
    result=orders.copy()
    for a,u in live.items():
        rel=state['relations'][a];kind=u['unit_type_id'];i=idx(a)
        legal=[e for e in foes if rel[e]['smac_attack_available']]
        hit=[e for e in legal if rel[e]['in_weapon_range']]
        prev='e'+str(orders[i]-6) if orders[i]>=6 else None
        cd=u['weapon_cooldown_loops'];src=u['position']
        moves={int(j):predicted_move(state,a,j)['destination'] for j in state['movement_candidates'][a]}
        ordered=lambda es:min(es,key=lambda e:(hp(foes[e]),rel[e]['distance']))
        if kind==4 and variant in ('beam','combined','auto'):
            # Outside command range but within physical reach the SC2 unit can auto-acquire.
            native=[e for e in foes if rel[e]['in_weapon_range']]
            if cd<=8 and not hit and native:
                result[i]=1;continue
            if variant=='auto':continue
            # Only fire at an available target in the ready window; beam splash
            # and removing a unit before it fires again both have value.
            if hit and cd<=8:
                def rank(e):
                    f=foes[e]; nearby=sum(1 for q,k in foes.items() if q!=e and math.dist(f['position'],k['position'])<2.2)
                    return (3 if hp(f)<=20 else 0)+(1 if f['unit_type_id']==73 else 0)+1.55*nearby+24/max(12,hp(f))
                result[i]=shot(max(hit,key=rank));continue
            melee=[e for e in foes if foes[e]['unit_type_id']==73]
            if cd>8 and melee and moves:
                closest=lambda p:min(math.dist(p,foes[e]['position']) for e in melee)
                if closest(src)<5.3:
                    good=[(closest(p),j) for j,p in moves.items() if
                          min(math.dist(p,x['position']) for x in foes.values())<=7.6 and closest(p)>closest(src)+.3]
                    if good:result[i]=max(good)[1];continue
        if variant not in ('hunter','commit','combined') or not big or kind==4:continue
        e=ordered(big);d=rel[e]['distance'];point=foes[e]['position']
        # Preserve a lethal attack on the original marked target.
        if prev in hit and prev!=e and hp(foes[prev])<=(15 if kind==73 else 13):continue
        if e in legal and (kind!=73 or e in hit or not hit):
            result[i]=shot(e)
        elif moves and (kind!=73 or variant=='commit') and d<=(13 if variant=='commit' else 10) and (cd>8 or not hit or variant=='commit'):
            closer=[(math.dist(p,point),j) for j,p in moves.items() if math.dist(p,point)<d-.15]
            if closer:result[i]=min(closer)[1]
    return result

class TeamPolicy:
    def __init__(self,variant):
        self.base=Incumbent();self.variant=variant;self.telemetry={}
    def act(self,payload,base_actions):
        orders=self.base.act(payload,base_actions)
        out=modify(payload['state'],orders,self.variant)
        self.telemetry={'base':orders,'changed':sum(a!=b for a,b in zip(out,orders))}
        return out
