"""Development feedback: enforce the intended local source count, or bind a reachable receiver."""
from pathlib import Path
import math
import sys
sys.path.insert(0,str(Path(__file__).resolve().parent))
from tactics_v1 import TeamPolicy as Previous, center, game, ready_coverage


class TeamPolicy(Previous):
    def __init__(self, variant):
        assert variant in ('strict_isolate','verified_bait')
        super().__init__({'strict_isolate':'isolate','verified_bait':'bait'}[variant])
        self.last_foes={}

    def isolate(self,state,actors,foes,actions):
        old_orders=list(actions)
        super().isolate(state,actors,foes,actions)
        ev=self.telemetry
        if ev['phase']=='isolate' and (ev['predicted_sources']>2 or ev['predicted_support']<=ev['predicted_sources']):
            actions[:]=old_orders
            ev.update(phase='incumbent',why='would_not_create_local_majority')
            self.used-=1

    def bait(self,state,actors,foes,actions):
        previous=self.last_foes
        self.last_foes={e:tuple(u['position']) for e,u in foes.items()}
        if self.phase=='search':
            if self.age>38 or len(actors)!=5:
                return
            choices=[]
            for e,enemy in foes.items():
                if e not in previous:
                    continue
                q=enemy['position']
                for a,u in actors.items():
                    if u['unit_type_id']==4:
                        continue
                    friends={b:v for b,v in actors.items() if b!=a}
                    point=center([v['position'] for v in friends.values()])
                    gap=math.dist(u['position'],q)
                    if gap>9 or math.dist(q,point)<gap+1 or math.dist(u['position'],point)<2:
                        continue
                    # Observed game displacement in the previous public decision window.
                    closing=math.dist(previous[e],point)-math.dist(q,point)
                    if closing<.20:
                        continue
                    support=ready_coverage(state,friends,e)
                    if len(support)!=1:
                        continue
                    route=[(q[i]-previous[e][i])+q[i] for i in (0,1)]
                    receivers=[b for b,v in friends.items() if b not in support and
                        (game.combat.engagement_reach(state,b,e) or 0)>=math.dist(route,v['position'])]
                    if not receivers:
                        continue
                    act,dest=game.move_toward(state,a,point,actions[game.index(a)])
                    if act==1 or math.dist(dest,q)<gap+.3:
                        continue
                    if game.legal_shot(state,a,e) and u['weapon_cooldown_loops']<=8:
                        continue
                    choices.append((-len(receivers),-closing,a,e,point,receivers))
            if not choices:
                return
            _,_,self.actor,self.target,self.anchor,receivers=min(choices)
            self.phase='pull'
            self.telemetry.update(expected_receivers=receivers)
        if self.phase=='pull' and self.used>=3:
            covered=(self.target in foes and len([a for a in actors if a!=self.actor and game.legal_shot(state,a,self.target)])>=2)
            if not covered:
                self.telemetry.update(phase='release',why='cover_unavailable_after_three',actor=self.actor,target=self.target)
                self.phase='done'
                return
        super().bait(state,actors,foes,actions)
