"""Public per-unit features and legal-action masks for the residual combat policy. numpy only.

One vector per allied unit slot (dead slots are all zeros): own state, team state, then five visible-enemy slots.
The same code runs inside the game worker and in the evaluation wrapper, so training and play never diverge.
"""
import math

import numpy as np

F_UNIT, F_TEAM, F_ENEMY, N_ENEMY = 21, 14, 12, 5
DIM = F_UNIT + F_TEAM + F_ENEMY * N_ENEMY
N_ACT = 11
KIND = {73: 0, 74: 1, 4: 2}
RANGE = {73: .1, 74: 6., 4: 7.}
RADIUS = {73: .5, 74: .625, 4: 1.}
MAX = {73: (100., 50.), 74: (80., 80.), 4: (200., 150.)}
SIGHT = 9.


def reach(kind, other):
    return RANGE[kind] + RADIUS[kind] + RADIUS[other]


def onehot(kind):
    out = [0., 0., 0.]
    out[KIND[kind]] = 1.
    return out


class Tracker:
    """Remembers the previous beat and each enemy's last known health; infers a kill when a visible enemy
    vanishes while an ally stands within sight of where it was."""

    def __init__(self):
        self.allies = None      # key -> (hp, shield, position)
        self.foes = None        # key -> (hp, shield, position, kind)
        self.known = {}         # key -> (hp+shield, kind) for every enemy ever seen
        self.dispersed = None
        self.roster_max = 1.

    def opening(self, live):
        pts = [u['position'] for u in live.values()]
        self.dispersed = max((math.dist(a, b) for a in pts for b in pts), default=0.) > 6.
        self.roster_max = sum(sum(MAX[u['unit_type_id']]) for u in live.values())

    def update(self, state):
        live = {a: u for a, u in state['allies'].items() if u['alive']}
        foes = state['visible_enemies']
        if self.dispersed is None and live:
            self.opening(live)
        for e, v in foes.items():
            self.known[e] = (v['health'] + v['shield'], v['unit_type_id'])
        if self.foes:
            for e, (hp, _, pos, kind) in self.foes.items():
                if hp > 0 and e not in foes and any(math.dist(u['position'], pos) <= SIGHT for u in live.values()):
                    self.known[e] = (0., kind)
        self.allies = {a: (u['health'], u['shield'], u['position'], u['unit_type_id']) for a, u in live.items()}
        self.foes = {e: (v['health'], v['shield'], v['position'], v['unit_type_id']) for e, v in foes.items()}

    def enemy_total(self):
        """Health of every enemy: last known value; an enemy never seen is assumed at full health."""
        unseen = 5 - len(self.known)
        return sum(hp for hp, _ in self.known.values()) + max(0, unseen) * self.roster_max / 5.


def legal(state, unit):
    mask = np.zeros(N_ACT, bool)
    u = state['allies'][unit]
    if not u['alive']:
        mask[0] = True
        return mask
    mask[1] = True
    for j in state['movement_candidates'][unit]:
        mask[int(j)] = True
    for e, rel in state['relations'][unit].items():
        if rel['smac_attack_available']:
            mask[6 + int(e[1:])] = True
    return mask


def features(state, tracker):
    """Return (x [5, DIM] float32, mask [5, 11] bool). Call before tracker.update(state)."""
    x = np.zeros((5, DIM), np.float32)
    mask = np.zeros((5, N_ACT), bool)
    live = {a: u for a, u in state['allies'].items() if u['alive']}
    if tracker.dispersed is None and live:
        tracker.opening(live)
    foes = state['visible_enemies']
    prev_allies, prev_foes = tracker.allies or {}, tracker.foes or {}
    n_alive = len(live)
    own_sum = sum(u['health'] + u['shield'] for u in live.values()) / tracker.roster_max
    foe_avg = sum((v['health'] + v['shield']) / sum(MAX[v['unit_type_id']]) for v in foes.values()) / len(foes) if foes else 1.0
    prev_own = sum(p[0] + p[1] for p in prev_allies.values()) / tracker.roster_max if prev_allies else own_sum
    prev_foe = sum(p[0] + p[1] for p in prev_foes.values()) / (sum(sum(MAX[p[3]]) for p in prev_foes.values()) or 1.) if prev_foes else foe_avg
    team = [n_alive / 5., own_sum, len(foes) / 5., foe_avg, own_sum - foe_avg, state['steps_remaining'] and (200 - state['steps_remaining']) / 60.,
            prev_own - own_sum, foe_avg - prev_foe, float(tracker.dispersed),
            sum(u['unit_type_id'] == 74 for u in live.values()) / 5., sum(u['unit_type_id'] == 73 for u in live.values()) / 5.,
            float(any(u['unit_type_id'] == 4 for u in live.values())), 0., 0.]
    for a, u in live.items():
        i = int(a[1:])
        kind = u['unit_type_id']
        hp, shield = u['health'], u['shield']
        before = prev_allies.get(a)
        lost = min(1., (before[0] + before[1] - hp - shield) / sum(MAX[kind])) if before else 0.
        near = [(math.dist(u['position'], v['position']), e, v) for e, v in foes.items()]
        near.sort()
        exposed = [n for n in near if n[0] <= reach(kind, n[2]['unit_type_id'])]
        has_legal = any(state['relations'][a][e]['smac_attack_available'] for e in foes)
        nearest = near[0] if near else None
        toward, ntype, nhp = 0., [0., 0., 0.], 1.
        if nearest:
            _, e, v = nearest
            ntype = onehot(v['unit_type_id'])
            nhp = (v['health'] + v['shield']) / sum(MAX[v['unit_type_id']])
            old = prev_foes.get(e)
            if old:
                step = (v['position'][0] - old[2][0], v['position'][1] - old[2][1])
                to_me = (u['position'][0] - old[2][0], u['position'][1] - old[2][1])
                norm = math.hypot(*step) * math.hypot(*to_me)
                toward = (step[0] * to_me[0] + step[1] * to_me[1]) / norm if norm > .01 else 0.
        team[12] = sum(math.dist(u['position'], w['position']) <= 3. for b, w in live.items() if b != a) / 4.
        team[13] = sum(math.dist(u['position'], w['position']) for b, w in live.items() if b != a) / 4. / 16.
        own = onehot(kind) + [hp / MAX[kind][0], shield / MAX[kind][1], min(u['weapon_cooldown_loops'] or 0., 30.) / 30.,
                              float((u['weapon_cooldown_loops'] or 0.) <= 8), u['position'][0] / 32., u['position'][1] / 32.,
                              min(1., min(u['position'][0], u['position'][1], 32. - u['position'][0], 32. - u['position'][1]) / 4.), lost,
                              float(bool(exposed)), min(3, len(exposed)) / 3., float(has_legal), float(bool(exposed) and not has_legal),
                              min(1., nearest[0] / 16.) if nearest else 1.] + ntype + [(toward + 1.) / 2., nhp]
        enemies = []
        for slot in range(N_ENEMY):
            e = 'e%d' % slot
            if e not in foes:
                enemies += [0.] * F_ENEMY
                continue
            v = foes[e]
            old = prev_foes.get(e)
            tw, dh = 0., 0.
            if old:
                step = (v['position'][0] - old[2][0], v['position'][1] - old[2][1])
                to_me = (u['position'][0] - old[2][0], u['position'][1] - old[2][1])
                norm = math.hypot(*step) * math.hypot(*to_me)
                tw = (step[0] * to_me[0] + step[1] * to_me[1]) / norm if norm > .01 else 0.
                dh = (old[0] + old[1] - v['health'] - v['shield']) / sum(MAX[v['unit_type_id']])
            enemies += [1.] + onehot(v['unit_type_id']) + [(v['health'] + v['shield']) / sum(MAX[v['unit_type_id']]),
                       (v['position'][0] - u['position'][0]) / 16., (v['position'][1] - u['position'][1]) / 16.,
                       math.dist(u['position'], v['position']) / 16., float(math.dist(u['position'], v['position']) <= reach(kind, v['unit_type_id'])),
                       float(bool(state['relations'][a][e]['smac_attack_available'])), (tw + 1.) / 2., min(1., dh)]
        x[i] = own + team + enemies
        mask[i] = legal(state, a)
    for a, u in state['allies'].items():
        if not u['alive']:
            mask[int(a[1:])] = legal(state, a)
    return x, mask
