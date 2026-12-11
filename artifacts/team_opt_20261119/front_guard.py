"""One intervention for the leading Zealot before the first friendly loss."""
from collections import deque
import importlib.util
import math
from pathlib import Path
import sys

ROOT=Path(__file__).resolve().parents[2]
spec=importlib.util.spec_from_file_location('guard_base',ROOT/'artifacts/team_tactics_20261119/split_muster.py')
base=importlib.util.module_from_spec(spec)
spec.loader.exec_module(base)
sys.path.insert(0,str(ROOT/'SMAC_skills/skills'))
from current.skills.damage_model import expected_attack_damage_details
from current.skills.movement_scoring import predicted_move,visible_volley_pressure,threat_count


class TeamPolicy:
    def __init__(self,variant):
        if variant!='front_guard':raise ValueError(variant)
        self.team=base.TeamPolicy('split_muster')
        self.history={}
        self.spent=False
        self.telemetry={}

    def act(self,payload,base_actions):
        orders=self.team.act(payload,base_actions)
        state=payload['state']
        live={k:u for k,u in state['allies'].items() if u['alive']}
        enemies=state['visible_enemies']
        for k,u in live.items():
            self.history.setdefault(k,deque(maxlen=3)).append(u['effective_health'])
        self.telemetry=dict(controller=self.team.telemetry['controller'],event=None)
        if (self.spent or self.team.telemetry['controller']!='muster_contact' or
            self.team.controller.muster.phase!='combat' or len(live)!=5 or not enemies):
            return orders
        zealots=[k for k,u in live.items() if u['unit_type_id']==73]
        if not zealots:return orders
        owner=min(zealots,key=lambda k:(min(r['distance'] for e,r in state['relations'][k].items() if e in enemies),k))
        u=live[owner];h=self.history[owner];max_hp=u['max_health']+u['max_shield']
        if len(h)<3 or h[0]<=h[1] or h[1]<=h[2] or h[0]-h[2]<.12*max_hp or h[2]>.8*max_hp:
            return orders
        # An ally's unchanged order must already address a threat to this unit.
        # Range is a public estimate, never proof of which unit the enemy targets.
        helpers=[]
        for k,ally in live.items():
            a=orders[int(k[1:])]
            enemy=f'e{a-6}'
            if k!=owner and a>=6 and enemy in enemies and ally['weapon_cooldown_loops']<=state['step_mul']:
                if state['relations'][k][enemy]['smac_attack_available'] and state['relations'][owner][enemy]['in_enemy_weapon_range']:
                    helpers.append(k)
        if not helpers:return orders
        i=int(owner[1:]);origin=u['position']
        def commit(action,why):
            if action!=orders[i]:
                self.spent=True
                self.telemetry.update(event=why,owner=owner,old=orders[i],new=action,helpers=helpers)
                orders[i]=action
            return orders
        # A legal, in-range finishing shot with an available damage estimate
        # takes precedence over retreat; leave a current finishing target intact.
        if u['weapon_cooldown_loops']<=state['step_mul']:
            finish=[]
            for e,v in enemies.items():
                rel=state['relations'][owner][e]
                if not rel['smac_attack_available'] or not rel['in_weapon_range']:continue
                dmg=expected_attack_damage_details(state,owner,e)['estimate']
                if dmg is not None and 0<v['effective_health']<=dmg:
                    attack=6+int(e[1:]);finish.append((attack!=orders[i],v['effective_health'],attack))
            if finish:
                return commit(min(finish)[-1],'finishing_attack')
        def support_gap(position):
            return min(math.dist(position,live[k]['position']) for k in helpers)
        gap=support_gap(origin);cur=visible_volley_pressure(state,owner,origin)
        initial_cover=threat_count(state,owner,origin);moves=[]
        for a in state['movement_candidates'][owner]:
            a=int(a);pos=predicted_move(state,owner,a)['destination']
            diff=cur-visible_volley_pressure(state,owner,pos)
            closure=gap-support_gap(pos)
            if closure>=.2 and diff>=1.5 and threat_count(state,owner,pos)<=initial_cover:
                moves.append((diff+.25*closure,-a))
        if moves:
            return commit(-max(moves)[1],'rejoin_support')
        return orders
