"""SC2 Protoss options operating on the five public action masks."""
import math
from pathlib import Path
import sys

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
sys.path.insert(0, str(ROOT / "artifacts/vision_command_20261120"))
import screen_command as game

RANGE = {4: 7, 73: .1, 74: 6}


def center(points):
    return tuple(sum(p[i] for p in points) / len(points) for i in (0, 1))


def ready_coverage(state, live, enemy):
    return [a for a in live if game.legal_shot(state, a, enemy)]


def threat_sources(live, foes, actor=None, point=None):
    return {e for e, foe in foes.items() if any(
        math.dist(point if a == actor else u['position'], foe['position']) <=
        RANGE[foe['unit_type_id']] + u['radius'] + foe['radius'] for a, u in live.items())}


class TeamPolicy:
    def __init__(self, variant):
        assert variant in ('isolate','bait','form_wait','form_only','hold')
        self.variant = variant
        self.base = game.split.TeamPolicy('split_muster')
        self.age = self.used = 0
        self.phase = 'search'
        self.anchor = self.actor = self.target = None
        self.slots = {}
        self.telemetry = {}

    def isolate(self, state, actors, foes, actions):
        """Briefly displace a unit applying a predicted strict reduction in distinct sources."""
        if self.used >= 3 or self.age > 42 or len(foes) < 2 or len(actors) != 5:
            return
        old = threat_sources(actors, foes)
        if len(old) < 2:
            return
        options = []
        for a, u in actors.items():
            # Keep a ready unit's immediate physically available attack.
            if u['weapon_cooldown_loops'] <= 8 and any(game.legal_shot(state, a, e) for e in foes):
                continue
            for move, point in game.destinations(state, a):
                sources = threat_sources(actors, foes, a, point)
                if not 1 <= len(sources) < len(old):
                    continue
                for e in sources:
                    friends = [b for b in actors if b != a and game.legal_shot(state, b, e)]
                    reach = game.combat.engagement_reach(state, a, e) or 0
                    supported = len(friends) + int(math.dist(point, foes[e]['position']) <= reach)
                    if supported < 2:
                        continue
                    options.append((len(sources), -supported, int(actions[game.index(a)] != move),
                                    -min(math.dist(point, f['position']) for f in foes.values()), a, e, move))
        if options:
            n, neg_support, _, _, a, e, move = min(options)
            self.used += 1
            self.telemetry.update(phase='isolate', actor=a, target=e, sources_before=len(old),
                                  predicted_sources=n, predicted_support=-neg_support, invocation=self.used)
            actions[game.index(a)] = move

    def bait(self, state, actors, foes, actions):
        if self.phase == 'done' or self.age > 38 or len(actors) < 4:
            return
        if self.phase == 'search':
            choices = []
            for e, enemy in foes.items():
                for a, u in actors.items():
                    if u['unit_type_id'] == 4:
                        continue
                    p, q = u['position'], enemy['position']
                    anchors = {b:v for b,v in actors.items() if b != a}
                    point = center([v['position'] for v in anchors.values()])
                    gap = math.dist(p, q)
                    if gap > 9 or math.dist(p, point) < 2 or math.dist(q,point) < gap + 1:
                        continue
                    near = [b for b, v in anchors.items() if math.dist(v['position'], p) <= 7]
                    if len(near) < 2:
                        continue
                    order, after = game.move_toward(state, a, point, actions[game.index(a)])
                    if order == 1 or math.dist(after, q) < gap + .3:
                        continue
                    choices.append((len(ready_coverage(state, anchors, e)), gap, -len(near), a, e, point))
            if not choices:
                return
            _, _, _, self.actor, self.target, self.anchor = min(choices)
            self.phase = 'pull'
        a, e = self.actor, self.target
        ev = self.telemetry
        ev.update(actor=a, target=e, anchor=self.anchor, age=self.used)
        if a not in actors or e not in foes:
            self.phase = 'done'
            ev.update(phase='release', why='lost_contact')
            return
        friends = {b:v for b,v in actors.items() if b!=a}
        coverage = ready_coverage(state,friends,e)
        if self.used >= 6 or (self.used and len(coverage) >= 2):
            self.phase = 'done'
            why = 'coverage' if len(coverage)>=2 else 'timeout'
            ev.update(phase='handoff',why=why,coverage=coverage)
            for b in coverage:
                actions[game.index(b)] = game.attack(e)
            return
        move, _ = game.move_toward(state,a,self.anchor,actions[game.index(a)])
        if move == 1:
            self.phase = 'done'
            ev.update(phase='release',why='at_anchor')
            return
        for b in friends:
            if b in coverage:
                actions[game.index(b)] = game.attack(e)
            elif not any(game.legal_shot(state,b,q) for q in foes):
                actions[game.index(b)] = 1
        actions[game.index(a)] = move
        self.used += 1
        ev.update(phase='pull',coverage=coverage)

    def deploy(self, state, actors, foes, actions):
        if self.phase == 'done':
            return
        if self.age == 1:
            self.anchor = center([u['position'] for u in actors.values()])
            xy = state['search_location']
            dx, dy = (xy[i]-self.anchor[i] for i in (0,1))
            length = math.hypot(dx,dy)
            dx,dy = (dx/length,dy/length) if length>.001 else (1,0)
            group = sorted(actors,key=lambda a:(actors[a]['unit_type_id']!=73,actors[a]['unit_type_id']==4,a))
            side = [0,-1,1,-2,2]
            for a,lane in zip(group,side):
                ahead = 1.6 if actors[a]['unit_type_id']==73 else -.7
                self.slots[a] = [self.anchor[0]+ahead*dx-1.7*lane*dy,self.anchor[1]+ahead*dy+1.7*lane*dx]
        contact = any(len(ready_coverage(state,actors,e))>=2 for e in foes)
        threatened = [a for a in actors if game.incoming(state,a)]
        reason = ('contact' if contact else 'exposed' if threatened else
                  'deadline' if self.age > 10 else None)
        if reason:
            self.phase = 'done'
            self.telemetry.update(phase='release',why=reason)
            return
        travel = (self.variant!='hold' and self.age<=5 and self.phase!='wait')
        moves = {}
        if travel:
            for a,u in actors.items():
                if math.dist(u['position'],self.slots[a])>1.3:
                    move,_ = game.move_toward(state,a,self.slots[a],actions[game.index(a)])
                    if move!=1:
                        moves[a] = move
        if not moves and self.variant=='form_only':
            self.phase='done'
            self.telemetry.update(phase='release',why='formation_budget')
            return
        self.phase = 'form' if moves else 'wait'
        for a in actors:
            actions[game.index(a)] = moves.get(a,1)
        self.telemetry.update(phase=self.phase,anchor=self.anchor,slots=self.slots)

    def act(self, payload, base_actions):
        original = self.base.act(payload,base_actions)
        actions = list(original)
        self.age += 1
        state = payload['state']
        actors = {a:u for a,u in state['allies'].items() if u['alive']}
        foes = state['visible_enemies']
        self.telemetry = {'phase':'incumbent','base_orders':list(actions),'layout':self.base.telemetry['controller']}
        if self.variant=='isolate':
            self.isolate(state,actors,foes,actions)
        elif self.variant=='bait':
            self.bait(state,actors,foes,actions)
        else:
            self.deploy(state,actors,foes,actions)
        return actions
