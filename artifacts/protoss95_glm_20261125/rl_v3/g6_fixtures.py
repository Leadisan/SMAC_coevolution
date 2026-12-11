"""Small synthetic PUBLIC bridge states. No engine or training dependencies."""
import math
from .fm_runtime import STATS, RACES

NAMES = {73:'Zealot',74:'Stalker',4:'Colossus',48:'Marine',51:'Marauder',54:'Medivac',
         105:'Zergling',107:'Hydralisk',9:'Baneling'}


def state(race, own=None, foes=None, step=0):
    # Each tuple: unit type, x, y, hp (optional), cooldown (optional).
    own = own if own is not None else [(RACES[race][1],8,8),(RACES[race][0],8,10)]
    foes = foes if foes is not None else [(RACES[race][0],12,8),(RACES[race][1],13,10)]
    def units(rows,prefix):
        result = {}
        for i,row in enumerate(rows):
            kind,x,y,*extra=row; _,radius,speed,reach,cd,hp,shield=STATS[kind]
            health=extra[0] if extra else hp
            result[f'{prefix}{i}']=dict(unit_type_id=kind,type=NAMES[kind],alive=health>0,position=[float(x),float(y)],
                health=float(health),max_health=hp,shield=shield,max_shield=shield,effective_health=health+shield,
                radius=radius,weapon_cooldown_loops=float(extra[1] if len(extra)>1 else 0),weapon_ready=True,
                tag=str(i+(10 if prefix=='e' else 0)),is_flying=kind==54,energy=100.,max_energy=200.,
                health_lost_since_previous_decision=0.,shield_lost_since_previous_decision=0.,
                speed_per_game_loop=speed,attack_upgrade_level=0,armor_upgrade_level=0,shield_upgrade_level=0)
        return result
    allies, enemies = units(own,'u'),units(foes,'e')
    for i in range(5):allies.setdefault(f'u{i}',dict(alive=False))
    s=dict(allies=allies,visible_enemies=enemies,movement_candidates={},relations={},heal_candidates={},
           steps_remaining=200-step,game_loop=8*step,search_location=[16.,16.],episode=1,
           action_contract={'movement_distance':2.},scenario_brief={})
    for k,u in allies.items():
        if not u['alive']:continue
        s['movement_candidates'][k]={}
        for a,(dx,dy) in {2:(0,2),3:(0,-2),4:(2,0),5:(-2,0)}.items():
            dest=[u['position'][0]+dx,u['position'][1]+dy]
            if min(dest)<0 or max(dest)>32:continue
            s['movement_candidates'][k][str(a)]=dict(destination=dest,direction={2:'N',3:'S',4:'E',5:'W'}[a],
                distances_to_visible_enemies={e:math.dist(dest,v['position']) for e,v in enemies.items()},
                distance_to_search_location=math.dist(dest,s['search_location']))
        rel={};kind=u['unit_type_id'];r=STATS[kind][3]
        for e,v in enemies.items():
            d=math.dist(u['position'],v['position']);compat=kind!=54 and not(kind==51 and v['unit_type_id']==54)
            native=d<=r+u['radius']+v['radius'] and compat
            limit=2. if kind in (73,105,9) else r
            enemyreach=STATS[v['unit_type_id']][3]+u['radius']+v['radius']
            rel[e]=dict(distance=d,in_weapon_range=native,in_enemy_weapon_range=d<=enemyreach and v['unit_type_id']!=54,
                        smac_attack_available=d<=limit and compat,smac_attack_distance_limit=limit,
                        native_weapon_range=r,weapon_range_status='in_range' if native else 'out_of_range',
                        enemy_weapon_range_status='in_range' if d<=enemyreach else 'out_of_range')
        s['relations'][k]=rel
        if kind==54:
            s['heal_candidates'][k]={str(6+int(j[1:])):dict(target=j,distance=math.dist(u['position'],v['position']),missing_health=v['max_health']-v['health'])
                for j,v in allies.items() if v['alive'] and v['unit_type_id']!=54 and v['health']<v['max_health'] and math.dist(u['position'],v['position'])<=4.}
    return s
