"""Distilled solo contact micro: a fitted attack gate plus a fitted cardinal move ordering."""
import json
import math
from pathlib import Path

from solo_skill import opportunity

DIRECTIONS = {2:(0,1),3:(0,-1),4:(1,0),5:(-1,0)}


def features(obs):
    own, enemy = map(int, obs['pair'].split('-'))
    return dict(attack_option=int(obs['attackable']),inside_weapon_range=int(bool(obs['in_range'])),
        distance=obs['distance'],cooldown=obs['cd'],own_hp=obs['own'],enemy_hp=obs['foe'],
        own_type=own,enemy_type=enemy)


def next_order(model, data, options, fallback):
    gate = model['gate']
    attack = gate['when_greater'] if data[gate['feature']] > gate['threshold'] else not gate['when_greater']
    if attack and data['attack_option']:
        return 'attack', None
    if options:
        by_name={'closer':lambda row:(row[0],row[1]),'farther':lambda row:(-row[0],row[1]),
                 'lower_id':lambda row:(row[1],), 'higher_id':lambda row:(-row[1],)}
        remaining,act = min(options,key=by_name[model['movement_ranker']])
        if remaining < data['distance']-.001:
            return 'move',act
    return 'fallback',fallback


class LearnedContact:
    def __init__(self, selection=None):
        self.model=json.loads(Path(__file__).with_name('learned_model.json').read_text())
        self.observation=None

    def act(self,payload,base_actions):
        state=payload['state']
        self.observation=None
        context=opportunity(state)
        if context is None:return base_actions
        actor,unit,target,enemy=context
        rel=state['relations'][actor][target]
        idx=int(actor[1:])
        entry=dict(actor=actor,target=target,pair=f"{unit['unit_type_id']}-{enemy['unit_type_id']}",
                   mode='learned',cd=unit['weapon_cooldown_loops'],distance=rel['distance'],
                   attackable=rel['smac_attack_available'],in_range=rel['in_weapon_range'],
                   incoming=rel['in_enemy_weapon_range'],own=unit['effective_health'],foe=enemy['effective_health'],
                   old=base_actions[idx])
        options=[]
        speed=state['unit_type_profiles'][str(unit['unit_type_id'])]['movement_speed_native']
        for key,move in state['movement_candidates'][actor].items():
            orig=unit['position']; dest=move['destination']; vector=[b-a for a,b in zip(orig,dest)]
            length=math.hypot(*vector)
            if length<=0:continue
            stride=min(length,speed*state['step_mul']/16)
            point=[p+d*stride/length for p,d in zip(orig,vector)]
            options.append((math.dist(point,enemy['position']),int(key)))
        kind,order=next_order(self.model,features(entry),options,base_actions[idx])
        if kind=='attack':
            order=6+int(target[1:])
        entry.update(new=order,decision=kind)
        self.observation=entry
        actions=base_actions.copy()
        actions[idx]=order
        return actions
