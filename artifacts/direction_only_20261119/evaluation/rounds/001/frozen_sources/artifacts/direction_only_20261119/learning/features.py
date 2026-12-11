"""Shared action-conditioned geometry using current team-visible data and its previous frame."""
from pathlib import Path
import math
import sys

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT / 'SMAC_skills/skills'))
from current.skills.movement_scoring import engagement_reach, predicted_move


NAMES = (
    'damage_ratio', 'remaining_cooldown', 'origin_coverage', 'visible_enemies',
    'candidate_count', 'target_melee', 'target_stalker', 'target_hp', 'target_reach_known',
    'current_range_margin', 'static_margin', 'dynamic_margin_next', 'dynamic_margin_ready',
    'static_in_range', 'dynamic_in_range', 'target_motion_known', 'target_speed',
    'projected_coverage', 'coverage_gain', 'dynamic_coverage', 'static_pressure',
    'dynamic_pressure', 'worst_enemy_margin', 'closest_other_enemy_dist',
    'target_dynamics_diff', 'ally_clearance', 'enemy_clearance', 'blocked_path',
    'nearest_support', 'other_allies_target_in_range', 'other_allies_near_target',
    'minimum_roster_sight_margin', 'my_previous_motion_alignment', 'my_previous_motion_known',
    'target_to_chased_ally_margin', 'target_to_owner_margin', 'dying_target_shots',
    'target_already_in_weapon_range_of_mates', 'max_nearby_enemy_speed', 'own_shield_fraction',
)


def public_positions(payload):
    state = payload['state']
    return dict(game_loop=state['game_loop'], **{
        key:{i:{'tag':u['tag'], 'position':list(u['position'])} for i,u in state[key].items() if u['alive']}
        for key in ('allies','visible_enemies')
    })


def displacement(previous, group, unit_id, current, current_loop, step_mul):
    old = (previous or {}).get(group, {}).get(unit_id)
    if old is None or old['tag'] != current['tag'] or previous['game_loop'] + step_mul != current_loop:
        return (0.,0.), False
    return tuple(a-b for a,b in zip(current['position'], old['position'])), True


def shift(p, v, factor):
    return tuple(a+factor*b for a,b in zip(p,v))


def clip(v, scale=1.):
    return max(-2., min(2., v/scale))


def forward(p, target, amount):
    d = math.dist(p, target)
    f = min(1., amount / d) if d else 0.
    return tuple(a+f*(b-a) for a,b in zip(p,target))


def gap_to_path(origin, endpoint, center, radii):
    vec = tuple(b-a for a,b in zip(origin,endpoint))
    dot = sum((b-a)*v for a,b,v in zip(origin,center,vec))
    denom = sum(v*v for v in vec)
    t = min(1., max(0., dot/denom)) if denom else 0.
    return math.dist(shift(origin,vec,t),center)-radii


def lookup(mapping, key):
    return mapping[key] if key in mapping else mapping[str(key)]


def extract(payload, owner, target, lower, inputs, previous=None):
    state = payload['state']
    aid, eid = f'u{owner}', f'e{target}'
    actor = state['allies'][aid]
    target_u = state['visible_enemies'].get(eid)
    origin = actor['position']
    allies = {k:u for k,u in state['allies'].items() if k!=aid and u['alive']}
    enemies = state['visible_enemies']
    cd = actor['weapon_cooldown_loops']
    horizon = max(1., min(3., cd/state['step_mul']))
    velocities = {k:displacement(previous,'visible_enemies',k,u,state['game_loop'],state['step_mul']) for k,u in enemies.items()}
    own_v, own_v_known = displacement(previous,'allies',aid,actor,state['game_loop'],state['step_mul'])
    reach = engagement_reach(state,aid,eid) if target_u else None
    known_target = reach is not None and target_u is not None
    if known_target:
        pos = target_u['position']
        tv, vk = velocities[eid]
        tnext, tready = shift(pos,tv,1), shift(pos,tv,horizon)
        current_margin = reach - math.dist(origin,pos)
        target_hp = target_u['effective_health']/(target_u['max_health']+target_u['max_shield'])
    else:
        pos, tv, vk = origin,(0.,0.),False
        current_margin, target_hp = 0.,0.
    target_type = target_u['unit_type_id'] if target_u else None
    hp = actor['effective_health'] / (actor['max_health']+actor['max_shield'])
    can_prior_attack = sum(bool(state['relations'][i].get(eid,{}).get('smac_attack_available')) for i in allies)
    other_range = sum(bool(state['relations'][i].get(eid,{}).get('in_weapon_range')) for i in allies)
    chase_pos = min([origin,*[x['position'] for x in allies.values()]],key=lambda q:math.dist(q,pos))
    target_speed = (state['unit_type_profiles'].get(str(target_type),{}).get('movement_speed_native') or 0.)*state['step_mul']/16
    types = {'any','air' if actor['is_flying'] else 'ground'}
    threats = []
    for tag,u in enemies.items():
        compatible = [w for w in state['unit_type_profiles'][str(u['unit_type_id'])].get('weapons',[]) if w.get('target_type') in types and w.get('range') is not None]
        if not compatible:
            continue
        weapon = max(compatible,key=lambda w:w['range'])
        threats.append((u, velocities[tag][0], weapon['range'] + actor['radius'] + u['radius'],
                        (weapon.get('base_damage') or 10.)*(weapon.get('hits_per_attack') or 1.)))
    result = {}
    for action in lower:
        dest = predicted_move(state,aid,int(action))['destination']
        cov = lookup(inputs['projected'], action)
        mm = [r-math.dist(dest,u['position']) for u,v,r,damage in threats]
        dm = [r-math.dist(dest,shift(u['position'],v,1)) for u,v,r,damage in threats]
        pressure = lambda margins: sum((max(0.,min(1.,.5+m/2))) * t[3] for m,t in zip(margins,threats))
        target_static = reach-math.dist(dest,pos) if known_target else 0.
        target_next = reach-math.dist(dest,tnext) if known_target else 0.
        target_ready = reach-math.dist(dest,tready) if known_target else 0.
        ally_path = min((gap_to_path(origin,dest,u['position'],actor['radius']+u['radius']) for u in allies.values() if not u['is_flying']),default=4.)
        enemy_path = min((gap_to_path(origin,dest,u['position'],actor['radius']+u['radius']) for u in enemies.values() if not u['is_flying']),default=4.)
        sight = lambda u: (state['unit_type_profiles'].get(str(u['unit_type_id']),{}).get('sight_range') or 9.)
        sight_margin = min((max([sight(actor)-math.dist(dest,u['position'])]+[
            sight(ally)-math.dist(ally['position'],u['position']) for ally in allies.values()]) for u in enemies.values()),default=0.)
        ally_target = forward(pos,chase_pos,target_speed*horizon)
        our_target = forward(pos,origin,target_speed*horizon)
        actor_move = tuple(b-a for a,b in zip(origin,dest))
        length = math.dist(origin,dest)
        values = [hp, clip(cd,24.), inputs['standing']/5, len(enemies)/5,len(lower)/4,
            target_type==73,target_type==74,target_hp,known_target,clip(current_margin,3),
            clip(target_static,3),clip(target_next,3),clip(target_ready,3),
            known_target and target_static>=0, known_target and target_ready>=0,vk,clip(math.hypot(*tv),2),
            cov/5,(inputs['standing']-cov)/5, sum(m>=0 for m in dm)/5,
            clip(pressure(mm),80),clip(pressure(dm),80),clip(max(dm,default=0.),4),
            clip(min((math.dist(dest,u['position']) for k,u in enemies.items() if k!=eid),default=12.),8),
            clip(target_next-target_static,2),clip(ally_path,2),clip(enemy_path,2),min(ally_path,enemy_path)<0,
            clip(min((math.dist(dest,u['position']) for u in allies.values()),default=12.),8),
            can_prior_attack/4, sum(math.dist(pos,u['position'])<6 for u in allies.values())/4,
            clip(sight_margin,4),clip(sum(a*b for a,b in zip(own_v,actor_move))/max(.01,length),2),
            own_v_known,clip(reach-math.dist(dest,ally_target),3) if known_target else 0.,
            clip(reach-math.dist(dest,our_target),3) if known_target else 0.,
            clip((target_u['effective_health'] if target_u else 0.)/(12+12*other_range),6),
            other_range/4, clip(max((math.hypot(*v) for u,v,r,d in threats if math.dist(dest,u['position'])<r+2),default=0.),2),
            actor['shield']/max(1,actor['max_shield'])]
        assert len(values)==len(NAMES) and all(math.isfinite(x) for x in values)
        result[int(action)] = [float(x) for x in values]
    return result
