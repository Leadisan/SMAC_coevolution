"""Public forward-path clearance for the second family of direction selectors."""
import math

from features import NAMES as OLD_NAMES, clip, displacement, extract as base_extract, gap_to_path, predicted_move, shift

EXTRA=('forward_ally_gap','forward_enemy_gap','forward_dynamic_ally_gap','forward_dynamic_enemy_gap',
       'front_ally_free_fraction','front_enemy_free_fraction','previous_order_alignment','previous_order_known',
       'previous_same_native_direction','previous_move','previous_attack','current_owner_speed',
       'target_margin_third','target_margin_twothirds','cover_third','cover_twothirds')
NAMES=OLD_NAMES+EXTRA


def path_metrics(state,previous,aid,origin,dest,group):
    actor=state['allies'][aid]
    vec=[b-a for a,b in zip(origin,dest)]
    step=math.hypot(*vec)
    direction=[v/max(.00001,step) for v in vec]
    gap,dynamic,free=4.,4.,1.
    for k,u in state[group].items():
        if k==aid or not u['alive'] or u['is_flying']!=actor['is_flying']:continue
        delta=[b-a for a,b in zip(origin,u['position'])]
        along=sum(x*y for x,y in zip(delta,direction))
        radius=actor['radius']+u['radius']
        if along>0:
            gap=min(gap,gap_to_path(origin,dest,u['position'],radius))
            side2=max(0.,sum(t*t for t in delta)-along*along)
            if side2<radius*radius:
                entry=along-math.sqrt(radius*radius-side2)
                free=min(free,max(0.,entry/max(.0001,step)))
        v,_=displacement(previous,group,k,u,state['game_loop'],state['step_mul'])
        mid=shift(u['position'],v,.5)
        if sum((b-a)*d for a,b,d in zip(origin,mid,direction))>0:
            dynamic=min(dynamic,gap_to_path(origin,dest,mid,radius))
    return clip(gap,2.),clip(dynamic,2.),free


def extract(payload,owner,target,lower,inputs,previous=None):
    s=payload['state'];aid,eid=f'u{owner}',f'e{target}'
    base=base_extract(payload,owner,target,lower,inputs,previous)
    actor=s['allies'][aid];origin=actor['position']
    v,_=displacement(previous,'allies',aid,actor,s['game_loop'],s['step_mul'])
    order=next(iter(actor['orders']),{}); target_point=order.get('target_position')
    if target_point is None and order.get('target_unit'):
        tag=order['target_unit']; u=s['visible_enemies'].get(tag) or s['allies'].get(tag)
        target_point=u['position'] if u else None
    previous_action=int(s['previous_action_ids'].get(aid,-1))
    target_unit=s['visible_enemies'].get(eid)
    target_relation=s['relations'][aid].get(eid,{})
    attack_range=target_relation.get('native_weapon_range')
    limit=target_relation.get('smac_attack_distance_limit')
    reach=min(attack_range+actor['radius']+target_unit['radius'],limit) if target_unit and attack_range is not None and limit is not None else None
    enemies=[]
    for k,u in s['visible_enemies'].items():
        r=s['relations'][aid].get(k,{})
        if r.get('enemy_weapon_range_status') not in ('in_range','out_of_range'):continue
        weapons=s['unit_type_profiles'][str(u['unit_type_id'])]['weapons']
        ranges=[w['range'] for w in weapons if w['target_type'] in ('any','air' if actor['is_flying'] else 'ground') and w.get('range') is not None]
        if ranges:enemies.append((u['position'], max(ranges)+u['radius']+actor['radius']))
    for a in lower:
        end=predicted_move(s,aid,a)['destination']
        vector=[b-o for b,o in zip(end,origin)];norm=math.hypot(*vector)
        gp,ga,freea=path_metrics(s,previous,aid,origin,end,'allies')
        ge,gd,freee=path_metrics(s,previous,aid,origin,end,'visible_enemies')
        if target_point:
            order_vec=[b-o for b,o in zip(target_point,origin)]
            alignment=sum(x*y for x,y in zip(order_vec,vector))/max(.00001,norm*math.hypot(*order_vec))
        else:alignment=0.
        partials=[shift(origin,vector,f) for f in (1/3,2/3)]
        margins=[clip(reach-math.dist(p,target_unit['position']),3) if reach is not None else 0. for p in partials]
        counts=[sum(math.dist(p,u)<=r for u,r in enemies)/5 for p in partials]
        extras=(gp,ge,ga,gd,freea,freee,alignment,target_point is not None,previous_action==a,
                2<=previous_action<=5,previous_action>=6,clip(math.hypot(*v),2),*margins,*counts)
        assert len(extras)==len(EXTRA) and all(math.isfinite(v) for v in extras)
        base[a].extend(float(v) for v in extras)
    return base
