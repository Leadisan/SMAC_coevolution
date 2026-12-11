"""Rank reachable targets by threat removed per estimated team firing time."""
import importlib.util
import math
from pathlib import Path

OLD=Path(__file__).resolve().parents[1]/'team_tactics_20261119'
def previous(name):
    spec=importlib.util.spec_from_file_location('fire_exchange_'+name,OLD/(name+'.py'))
    mod=importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod
split=previous('split_muster')
combat=previous('policy')


class TeamPolicy:
    def __init__(self,variant):
        if variant not in ('fire_exchange','giant_exchange'):
            raise ValueError(variant)
        self.base=split.TeamPolicy('split_muster')
        self.variant=variant
        self.telemetry={}

    def act(self,payload,base_actions):
        actions=self.base.act(payload,base_actions)
        state=payload['state']
        foes=state['visible_enemies']
        actors=list(payload['questions'])
        attacking=[a for a in actors if actions[int(a[1:])]>=6]
        self.telemetry={'controller':self.base.telemetry['controller'],'retargets':0}
        if len(attacking)<2 or len(foes)<2:
            return actions
        if self.base.telemetry['controller']=='muster_contact' and self.base.controller.muster.phase=='muster':
            return actions
        if self.variant=='giant_exchange' and not any(u['unit_type_id']==4 for u in foes.values()):
            return actions
        allies=state['allies']
        reach={a:[e for e in foes if state['relations'][a][e]['smac_attack_available']]
               for a in attacking}
        if not any(len(opts)>1 for opts in reach.values()):
            return actions
        # Reverse static public profiles to estimate the enemy's potential hit.
        # There is no observation or assumption of its current cooldown or order.
        reversed_state={'allies':foes,'visible_enemies':allies,'unit_type_profiles':state['unit_type_profiles']}
        pressure={}
        team_fire={}
        damage={}
        for e,enemy in foes.items():
            threats=[]
            incoming=0.
            for a in actors:
                u=allies[a];r=state['relations'][a][e];d=r['distance']
                gap=max(0.,d-(combat.engagement_reach(state,a,e) or 1.0))
                # Readied units already in range contribute one shot. Slow
                # reinforcements contribute less as distance/cooldown grow.
                travel_discount=1/(1+gap)
                cd_discount=1/(1+u['weapon_cooldown_loops']/(2*state['step_mul']))
                hit=combat.attack_budget(state,a,e)
                damage[a,e]=hit
                incoming+=hit*travel_discount*cd_discount
                reverse_hit=combat.attack_budget(reversed_state,e,a)
                reach_est={73:1.8,74:6.8,4:8.}.get(enemy['unit_type_id'],5.)
                contact=1. if r['in_enemy_weapon_range'] else 1/(1+max(0.,d-reach_est))
                scan=1.
                if enemy['unit_type_id']==4:
                    scan+=.7*combat.splash_neighbors(enemy['position'],u,{x:allies[x] for x in actors})
                threats.append(reverse_hit*contact*scan)
            pressure[e]=max(threats,default=0.)
            team_fire[e]=incoming
        reserved=dict.fromkeys(foes,0.)
        # Preserve any imminent kill the frozen controller already allocated.
        for a in attacking:
            i=int(a[1:]);e='e'+str(actions[i]-6)
            if allies[a]['weapon_cooldown_loops']<=state['step_mul'] and state['relations'][a][e]['in_weapon_range']:
                reserved[e]+=damage[a,e]
        forced={e for e in foes if reserved[e]>=foes[e]['effective_health']}
        predicted=dict.fromkeys(foes,0.)
        for a in sorted(attacking,key=lambda k:(len(reach[k]),k)):
            i=int(a[1:]); old='e'+str(actions[i]-6)
            if old in forced:
                continue
            options=[e for e in reach[a] if e not in forced and predicted[e]<foes[e]['effective_health']]
            if not options:
                continue
            def grade(e):
                enemy=foes[e]
                health=max(1.,enemy['effective_health'])
                value=(.7+pressure[e])*team_fire[e]/health
                if allies[a]['unit_type_id']==4:
                    value*=1+.65*combat.splash_neighbors(allies[a]['position'],enemy,foes)
                if allies[a]['unit_type_id']==73:
                    value/=1+.35*state['relations'][a][e]['distance']
                return value*(1.18 if e==old else 1.)
            chosen=max(options,key=grade)
            if allies[a]['weapon_cooldown_loops']<=state['step_mul'] and state['relations'][a][chosen]['in_weapon_range']:
                predicted[chosen]+=damage[a,chosen]
            actions[i]=6+int(chosen[1:])
            self.telemetry['retargets']+=int(chosen!=old)
        return actions
