"""One locked StarCraft II enemy, one moving unit, and two named receivers."""
from itertools import combinations
import math
from pathlib import Path
import sys
sys.path.insert(0,str(Path(__file__).resolve().parent))
from tactics_v1 import TeamPolicy as Previous, center, game


class TeamPolicy(Previous):
    def __init__(self,variant):
        assert variant=='tracked_bait'
        super().__init__('bait')
        self.first_closest={}
        self.previous={}
        self.receivers=[]
        self.handoff_age=0
        self.confirmed=set()
        self.previous_cooldowns={}

    def bait(self,state,actors,foes,actions):
        evid=self.telemetry
        last=self.previous
        self.previous={e:tuple(v['position']) for e,v in foes.items()}
        for e,q in self.previous.items():
            self.first_closest.setdefault(e,min(actors,key=lambda a:math.dist(actors[a]['position'],q)))
        if self.phase=='search' and self.age<=32 and len(actors)==5:
            choices=[]
            for e,q in self.previous.items():
                if e not in last:continue
                a=self.first_closest[e]
                actor=actors[a];p=actor['position']
                if actor['unit_type_id']==4 or a not in actors:continue
                # Use only motion and identities that the SC2 team publicly observed.
                nearest=min(math.dist(u['position'],q) for u in actors.values())
                if math.dist(q,p)>nearest+.8:continue
                if math.dist(q,p)>8 or math.dist(last[e],p)-math.dist(q,p)<.2:continue
                if game.legal_shot(state,a,e) and actor['weapon_cooldown_loops']<=8:continue
                friends=[b for b in actors if b!=a]
                for pair in combinations(friends,2):
                    square=center([actors[b]['position'] for b in pair])
                    gap=math.dist(q,square)
                    if math.dist(p,square)<2 or gap<math.dist(q,p)+.8:continue
                    if sum(game.legal_shot(state,b,e) for b in pair)!=1:continue
                    step=2.0
                    future=[x+(y-x)*min(1,step/max(.01,gap)) for x,y in zip(q,square)]
                    if any(math.dist(actors[b]['position'],future)>(game.combat.engagement_reach(state,b,e) or 0) for b in pair):continue
                    if max(actors[b]['weapon_cooldown_loops'] for b in pair)>16:continue
                    move,dest=game.move_toward(state,a,square,actions[game.index(a)])
                    if move==1 or math.dist(dest,q)<math.dist(p,q)+.3:continue
                    choices.append((gap,-(math.dist(last[e],p)-math.dist(q,p)),e,a,pair,square))
            if choices:
                _,_,self.target,self.actor,self.receivers,self.anchor=min(choices)
                self.phase='pull'
        if self.phase not in ('pull','handoff'):return
        a,e=self.actor,self.target
        evid.update(actor=a,target=e,anchor=self.anchor,receivers=self.receivers)
        if any(b not in actors for b in [a,*self.receivers]) or e not in foes:
            self.phase='done';evid.update(phase='release',why='lost_role_or_visible_target')
            return
        shots=[b for b in self.receivers if game.legal_shot(state,b,e)]
        if self.phase=='pull' and self.used and len(shots)==2:
            self.phase='handoff'
        if self.phase=='handoff':
            for b,cd in self.previous_cooldowns.items():
                if actors[b]['weapon_cooldown_loops']>max(0,cd-8)+.25:
                    self.confirmed.add(b)
            if self.handoff_age>=3 or set(self.receivers)<=self.confirmed or len(shots)<2:
                self.phase='done';evid.update(phase='release',why='end_handoff',actual_fired=sorted(self.confirmed))
                return
            self.previous_cooldowns={b:actors[b]['weapon_cooldown_loops'] for b in shots}
            self.handoff_age+=1
            for b in shots:
                actions[game.index(b)]=game.attack(e)
            evid.update(phase='handoff',why='coverage' if self.handoff_age==1 else 'continue',coverage=shots)
            return
        move,_=game.move_toward(state,a,self.anchor,actions[game.index(a)])
        if self.used>=3 or move==1:
            self.phase='done';evid.update(phase='release',why='pull_limit')
            return
        actions[game.index(a)]=move
        for b in self.receivers:
            if b in shots:actions[game.index(b)]=game.attack(e)
            elif not any(game.legal_shot(state,b,k) for k in foes):actions[game.index(b)]=1
        self.used+=1
        evid.update(phase='pull',coverage=shots)
