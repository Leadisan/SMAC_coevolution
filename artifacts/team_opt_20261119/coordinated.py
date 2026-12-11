"""Test supported volleys during an existing muster and priority on visible Colossi."""
from copy import copy
import importlib.util
import math
from pathlib import Path

PREVIOUS = Path(__file__).resolve().parents[1] / 'team_tactics_20261119'

def load_previous(name):
    spec = importlib.util.spec_from_file_location('frozen_tactics_'+name, PREVIOUS/(name+'.py'))
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module

split = load_previous('split_muster')
fight = load_previous('policy')

class TeamPolicy:
    def __init__(self,variant):
        if variant not in ('joined_fire','front_window','counter_giant'):
            raise ValueError(variant)
        self.variant=variant
        self.base=split.TeamPolicy('split_muster')
        self.telemetry={}

    def act(self,payload,base_actions):
        orders=self.base.act(payload,base_actions)
        staged=self.base.telemetry['controller']=='muster_contact'
        gathering=staged and self.base.controller.muster.phase=='muster'
        self.telemetry={'controller':self.base.telemetry['controller'],'phase':'muster' if gathering else 'combat'}
        state=payload['state']
        if self.variant=='counter_giant':
            if not gathering:
                self.attack_supported_giant(state,orders)
            return orders
        if not gathering or not state['visible_enemies']:
            return orders

        # Bring deployed fire to bear without ordering isolated units to chase.
        # Run the ordinary selector once in a disposable copy for target identity.
        active=[a for a,u in state['allies'].items() if u['alive']]
        ready={}
        for a in active:
            if state['allies'][a]['weapon_cooldown_loops']>state['step_mul']:
                continue
            for e,rel in state['relations'][a].items():
                if rel['smac_attack_available'] and rel['in_weapon_range'] is True:
                    ready.setdefault(e,[]).append(a)
        if not any(len(members)>=2 for members in ready.values()):
            return orders
        combat=self.base.controller.combat
        preview=copy(combat).act(payload,base_actions)
        if self.variant=='joined_fire':
            for a in active:
                i=int(a[1:])
                action=preview[i]
                group=ready.get('e'+str(action-6),[])
                if action>=6 and a in group and len(group)>=2:
                    orders[i]=action
            return orders

        # Switch the whole force only where at least three already have a
        # native, currently legal attack on the same visible enemy and two are ready.
        for e,group in ready.items():
            support=sum(state['relations'][a][e]['smac_attack_available']
                        and state['relations'][a][e]['in_weapon_range'] is True for a in active)
            if len(group)>=2 and support>=3:
                self.base.controller.muster.phase='combat'
                self.telemetry['phase']='early_contact'
                return combat.act(payload,base_actions)
        return orders

    def attack_supported_giant(self,state,orders):
        allies={a:u for a,u in state['allies'].items() if u['alive']}
        foes=state['visible_enemies']
        candidates=[]
        for e,enemy in foes.items():
            if enemy['unit_type_id']!=4:
                continue
            shooters=[a for a in allies if state['relations'][a][e]['smac_attack_available']
                      and state['relations'][a][e]['in_weapon_range'] is True]
            ready=[a for a in shooters if allies[a]['weapon_cooldown_loops']<=state['step_mul']]
            if len(shooters)<3 or len(ready)<2:
                continue
            # An enemy giant threatening a closely placed pair is an expensive
            # unit to leave firing. Estimate focus feasibility from current fire.
            exposed=[a for a in allies if state['relations'][a][e]['distance']<=8.2]
            clustered=any(math.dist(allies[a]['position'],allies[b]['position'])<=3
                          for i,a in enumerate(exposed) for b in exposed[i+1:])
            if clustered:
                volume=sum(fight.attack_budget(state,a,e) for a in shooters)
                candidates.append((enemy['effective_health']/max(1.,volume),e,shooters))
        if not candidates:
            return
        _,target,shooters=min(candidates)
        # Keep the incumbent's finishing fire on visible enemies whose remaining
        # health is covered by this window's existing readied shooters.
        reserved={}
        for a,unit in allies.items():
            old=orders[int(a[1:])]
            if old<6 or unit['weapon_cooldown_loops']>state['step_mul']:
                continue
            e='e'+str(old-6)
            if e in foes and state['relations'][a][e]['in_weapon_range'] is True:
                reserved[e]=reserved.get(e,0.)+fight.attack_budget(state,a,e)
        for a in shooters:
            i=int(a[1:])
            if orders[i]<6:
                continue
            original='e'+str(orders[i]-6)
            if reserved.get(original,0.) < foes[original]['effective_health']:
                orders[i]=6+int(target[1:])
