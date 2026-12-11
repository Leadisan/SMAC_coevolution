"""Group separated Protoss units before the first engagement in SMACv2."""
import math
import statistics
import sys
from pathlib import Path

SKILLS = Path(__file__).resolve().parents[2] / 'SMAC_skills/skills'
if str(SKILLS) not in sys.path:
    sys.path.insert(0,str(SKILLS))
from current.skills.movement_scoring import predicted_move

VARIANTS=('rally','rear_rally','rally_volley')


class TeamPolicy:
    def __init__(self,variant):
        if variant not in VARIANTS:
            raise ValueError(variant)
        self.variant=variant
        self.phase='start'
        self.age=0
        self.slots={}
        self.ready_age=0

    def initial_orders(self, state, allies):
        positions=[u['position'] for u in allies.values()]
        extent=max(math.dist(a,b) for a in positions for b in positions)
        if extent<=6:
            self.phase='combat'
            return
        center_x,center_y=state.get('search_location') or (16.,16.)
        xs,ys=zip(*positions)
        x=statistics.median(xs)
        y=statistics.median(ys)
        toward_center=1 if center_x>=x else -1
        # Keep units on the same side where they already spawned. A rear muster
        # lets the forward unit walk back while distant teammates converge.
        if self.variant!='rally':
            rear=sorted(xs,reverse=toward_center<0)
            x=rear[1]
        self.anchor=(max(2.0,min(30.0,x)),max(2.5,min(29.5,y)))
        for melee in (True,False):
            group=[k for k,u in allies.items() if (u['type'].lower().startswith('zealot'))==melee]
            group.sort(key=lambda k:allies[k]['position'][1])
            for n,k in enumerate(group):
                self.slots[k]=(self.anchor[0]+toward_center*(1.15 if melee else -0.8),
                               self.anchor[1]+(n-(len(group)-1)/2)*1.35)
        self.phase='muster'

    def act(self,payload,base_actions):
        state=payload['state']
        orders=list(base_actions)
        live={k:u for k,u in state['allies'].items() if u['alive']}
        if self.phase=='start':
            self.initial_orders(state,live)
        if self.phase=='combat':
            return orders
        self.age+=1
        distance={k:math.dist(u['position'],self.slots[k]) for k,u in live.items()}
        gathered=sum(v<=3.4 for v in distance.values())
        ready=gathered>=min(4,len(live)) and max(distance.values(),default=0)<=7
        # In the volley variant, a formed group waits briefly for the enemy to
        # enter reach rather than immediately launching five separate approaches.
        self.ready_age=self.ready_age+1 if ready else 0
        attackable={k:[e for e,rel in state['relations'][k].items() if rel['smac_attack_available']]
                    for k in live}
        near_contact=sum(bool(v) for v in attackable.values())
        if self.variant=='rally_volley':
            release=ready and (near_contact>=2 or self.ready_age>=8)
        else:
            release=ready or (near_contact>=3 and gathered>=3)
        if release or self.age>30 or len(live)<3:
            self.phase='combat'
            return orders
        for k,u in live.items():
            i=int(k[1:])
            close=distance[k]<=1.35
            can_shoot=attackable[k] and u['weapon_cooldown_loops']<=state['step_mul']
            if can_shoot and (close or (self.variant=='rally' and distance[k]<3.4)):
                if orders[i] not in [6+int(e[1:]) for e in attackable[k]]:
                    enemy=min(attackable[k],key=lambda e:(state['visible_enemies'][e]['effective_health'],
                                                          state['relations'][k][e]['distance']))
                    orders[i]=6+int(enemy[1:])
                continue
            if close:
                orders[i]=1
                continue
            options=[(distance[k],1)]
            for a in state['movement_candidates'][k]:
                a=int(a)
                dest=predicted_move(state,k,a)['destination']
                options.append((math.dist(dest,self.slots[k]),a))
            orders[i]=min(options)[1]
        return orders
