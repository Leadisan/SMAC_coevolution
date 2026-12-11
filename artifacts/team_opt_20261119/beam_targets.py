"""Choose a Colossus beam target only when its current order is already an attack."""
import importlib.util
import math
from pathlib import Path

OLD = Path(__file__).resolve().parents[1] / 'team_tactics_20261119'


def previous(stem):
    spec=importlib.util.spec_from_file_location('beam_previous_'+stem,OLD/(stem+'.py'))
    mod=importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


base=previous('split_muster')
combat=previous('policy')


def shot_size(state,actor,target):
    """Primary damage for ranking, with an explicit fallback for effect-based weapons."""
    data=combat.expected_attack_damage_details(state,actor,target)
    if data['estimate'] is not None:
        return data['estimate']
    target_unit=state['visible_enemies'][target]
    if state['allies'][actor]['unit_type_id']==4:
        attrs=state['unit_type_profiles'].get(str(target_unit['unit_type_id']),{}).get('attributes') or []
        # Old fallback is 12 for missing profiles. Use a relative light-target
        # preference, not a claim about observed damage or shield spillover.
        return 12.0*(1.35 if 1 in attrs else 1.)
    return 12.0


def cross_beam(actor_xy,primary_xy,other_xy):
    x,y=primary_xy
    dx,dy=x-actor_xy[0],y-actor_xy[1]
    d=max(.01,math.hypot(dx,dy))
    ox,oy=other_xy[0]-x,other_xy[1]-y
    depth=abs((ox*dx+oy*dy)/d)
    width=abs((oy*dx-ox*dy)/d)
    # Overlap of two visible positions with the beam's potential path. Never
    # credit this proxy as direct damage against another actor's kill budget.
    return max(0.,1.-depth/1.45)*max(0.,1.-width/2.45)


def choose_targets(state,orders):
    enemies=state['visible_enemies']
    ready={}
    reserved={e:0. for e in enemies}
    for a,u in state['allies'].items():
        action=orders[int(a[1:])]
        if not u['alive'] or action<6 or u['weapon_cooldown_loops']>state['step_mul']:
            continue
        e='e'+str(action-6)
        rel=state['relations'][a].get(e,{})
        if not rel.get('smac_attack_available') or rel.get('in_weapon_range') is not True:
            continue
        direct=shot_size(state,a,e)
        ready[a]=(e,direct)
        reserved[e]+=direct
    changes=[]
    for a,(old,direct) in ready.items():
        if state['allies'][a]['unit_type_id']!=4:
            continue
        legal=[e for e in enemies if state['relations'][a][e]['smac_attack_available']
               and state['relations'][a][e]['in_weapon_range'] is True]
        if len(legal)<2:
            continue
        reserved[old]-=direct
        hp={e:max(0.,u['effective_health']-reserved[e]) for e,u in enemies.items()}
        if 0<hp[old]<=direct:
            reserved[old]+=direct
            continue
        origin=state['allies'][a]['position']
        weights={e:shot_size(state,a,e) for e in enemies}
        values={}; overlaps={}
        for e in legal:
            primary=min(hp[e],weights[e])
            neighbors={v:cross_beam(origin,enemies[e]['position'],u['position'])
                       for v,u in enemies.items() if v!=e and not u.get('is_flying',False)}
            extra=sum(.72*w*min(weights[v], hp[v]) for v,w in neighbors.items())
            finish=weights[e]*.85 if 0<hp[e]<=weights[e] else 0.
            # When coverage is similar, prefer finishing an existing, partially
            # reduced target with others already addressing it.
            ratio=enemies[e]['effective_health']/max(1.,enemies[e]['max_health']+enemies[e]['max_shield'])
            values[e]=primary*(1.35-.35*ratio)+extra+finish
            overlaps[e]=[v for v,w in neighbors.items() if w>.05]
        best=max(legal,key=lambda e:(values[e],e==old))
        target=best if values[best]>values[old]+.18*direct else old
        reserved[target]+=weights[target]
        if target!=old:
            orders[int(a[1:])]=6+int(target[1:])
            changes.append({'actor':a,'from':old,'to':target,'possible_secondary':overlaps[target],
                            'old_score':round(values[old],2),'new_score':round(values[target],2)})
    return changes


class TeamPolicy:
    def __init__(self,variant):
        if variant!='beam_targets':
            raise ValueError(variant)
        self.incumbent=base.TeamPolicy('split_muster')
        self.telemetry={}

    def act(self,payload,base_actions):
        orders=self.incumbent.act(payload,base_actions)
        changes=choose_targets(payload['state'],orders)
        self.telemetry=dict(self.incumbent.telemetry,retargets=changes)
        return orders
