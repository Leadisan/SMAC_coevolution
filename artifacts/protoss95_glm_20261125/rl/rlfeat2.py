"""Public per-unit features for the residual combat policy, second version. numpy only.

Corrections against rlfeat.py: exposure is two directed fields (an enemy can strike me / I can strike an enemy);
the team's enemy-health change compares the same visible set with one weighting; liveness is an explicit mask;
each unit sees its teammates' health, cooldown, position, legal target and the baseline command; and a variant
carries the last few beats of real actions and health changes (fixed window, oldest frame first). 'histshuf' is a
control with the same frames in a beat-dependent random order.

The same function is fed by recorded traces offline and by the live payload in the game.
"""
import math

import numpy as np

N_ACT, N_ENEMY, N_MATE, K_HIST = 11, 5, 4, 4
F_OWN, F_TEAM, F_ENEMY, F_MATE, F_HIST = 22, 14, 13, 22, 20
DIM_CUR = F_OWN + F_TEAM + F_ENEMY * N_ENEMY + F_MATE * N_MATE
DIMS = dict(memless=DIM_CUR, hist=DIM_CUR + F_HIST * K_HIST, histshuf=DIM_CUR + F_HIST * K_HIST)
HIDDENS = dict(memless=128, hist=112, histshuf=112)
KIND = {73: 0, 74: 1, 4: 2}
RANGE = {73: .1, 74: 6., 4: 7.}
RADIUS = {73: .5, 74: .625, 4: 1.}
MAX = {73: (100., 50.), 74: (80., 80.), 4: (200., 150.)}
SIGHT = 9.


def onehot(kind):
    out = [0., 0., 0.]
    out[KIND[kind]] = 1.
    return out


def strikes(attacker, target, distance):
    """Can a unit of the attacker's type strike a target of that type at this centre distance."""
    return RANGE[attacker] + RADIUS[attacker] + RADIUS[target] >= distance


def frac(u):
    return (u['hp'] + u['sh']) / sum(MAX[u['t']])


def frac_total(total, kind):
    return total / sum(MAX[kind])


def from_trace(row):
    """Observation in the common form from one recorded trace row (analysis only)."""
    allies = {('u%d' % i): dict(t=0, pos=[0., 0.], hp=0., sh=0., cd=None, alive=False) for i in range(5)}
    for k, u in row['allies'].items():
        allies[k] = dict(t=u[0], pos=list(u[1]), hp=float(u[2]), sh=float(u[3]), cd=u[4], alive=True)
    foes = {e: dict(t=v[0], pos=list(v[1]), hp=float(v[2]), sh=float(v[3])) for e, v in row['visible_enemies'].items()}
    # the beat is the decision index (0 for the first decision), the same as in the live payload
    return dict(allies=allies, foes=foes, legal={('u%d' % i): np.array(row['masks'][i], bool) for i in range(5)}, beat=row['step'] - 1)


def from_payload(state, orders):
    """Observation in the common form from the live payload and the baseline's orders."""
    allies = {a: dict(t=u['unit_type_id'], pos=list(u['position']), hp=float(u['health']), sh=float(u['shield']),
                      cd=u.get('weapon_cooldown_loops'), alive=bool(u['alive'])) for a, u in state['allies'].items()}
    foes = {e: dict(t=v['unit_type_id'], pos=list(v['position']), hp=float(v['health']), sh=float(v['shield']))
            for e, v in state['visible_enemies'].items()}
    legal = {}
    for a, u in state['allies'].items():
        mask = np.zeros(N_ACT, bool)
        if not u['alive']:
            mask[0] = True
        else:
            mask[1] = True
            for j in state['movement_candidates'][a]:
                mask[int(j)] = True
            for e, rel in state['relations'][a].items():
                if rel['smac_attack_available']:
                    mask[6 + int(e[1:])] = True
        legal[a] = mask
    return dict(allies=allies, foes=foes, legal=legal, beat=_beat(state))


def _beat(state):
    return 200 - state['steps_remaining']


class Tracker:
    """Previous observation, enemy bookkeeping (seen, lost from sight, seen again, dead) and the history window."""

    def __init__(self):
        self.allies = None
        self.foes = None
        self.known = {}
        self.dispersed = None
        self.roster_max = 1.
        self.window = []

    def opening(self, live):
        pts = [u['pos'] for u in live.values()]
        self.dispersed = max((math.dist(a, b) for a in pts for b in pts), default=0.) > 6.
        self.roster_max = sum(sum(MAX[u['t']]) for u in live.values())

    def update(self, obs, compact):
        live = {a: u for a, u in obs['allies'].items() if u['alive']}
        if self.dispersed is None and live:
            self.opening(live)
        for e, v in obs['foes'].items():
            self.known[e] = dict(hp=v['hp'] + v['sh'], t=v['t'], dead=False)
        if self.foes:
            for e, v in self.foes.items():
                if v['hp'] > 0 and e not in obs['foes'] and any(math.dist(u['pos'], v['pos']) <= SIGHT for u in live.values()):
                    if e in self.known:
                        self.known[e]['dead'] = True
        self.allies = {a: dict(hp=u['hp'] + u['sh'], pos=u['pos'], t=u['t'], legal=bool(obs['legal'][a][6:].any())) for a, u in live.items()}
        self.foes = {e: dict(hp=v['hp'] + v['sh'], pos=v['pos'], t=v['t']) for e, v in obs['foes'].items()}
        self.window.append(compact)
        self.window = self.window[-K_HIST:]

    def enemies_dead(self):
        return sum(1 for k in self.known.values() if k['dead'])


def features(obs, orders, tracker, variant):
    """Return (x [5, DIM], alive [5]). Call before tracker.update()."""
    D = DIMS[variant]
    cur = np.zeros((5, DIM_CUR), np.float32)
    alive = np.array([obs['allies']['u%d' % i]['alive'] for i in range(5)], bool)
    live = {a: u for a, u in obs['allies'].items() if u['alive']}
    foes = obs['foes']
    if tracker.dispersed is None and live:
        tracker.opening(live)
    prev_allies, prev_foes = tracker.allies or {}, tracker.foes or {}
    beat = obs['beat']
    n_alive = len(live)
    own_sum = sum(u['hp'] + u['sh'] for u in live.values()) / tracker.roster_max
    foe_mean = sum(frac(v) for v in foes.values()) / len(foes) if foes else 1.0
    same_set = bool(foes) and set(foes) == set(prev_foes)
    d_foe = sum(frac_total(prev_foes[e]['hp'], prev_foes[e]['t']) - frac(foes[e]) for e in foes) / len(foes) if same_set else 0.
    team = [n_alive / 5., own_sum, len(foes) / 5., foe_mean, own_sum - foe_mean, 0., d_foe, float(bool(foes) != bool(prev_foes) or (bool(foes) and not same_set)),
            beat / 60., float(tracker.dispersed), sum(u['t'] == 74 for u in live.values()) / 5., sum(u['t'] == 73 for u in live.values()) / 5.,
            float(any(u['t'] == 4 for u in live.values())), tracker.enemies_dead() / 5.]
    compact = np.zeros((5, F_HIST), np.float32)
    prev_own_sum = sum(p['hp'] for p in prev_allies.values()) / tracker.roster_max if prev_allies else own_sum
    team[5] = prev_own_sum - own_sum
    ids = ['u%d' % i for i in range(5)]
    for a in ids:
        u = obs['allies'][a]
        if not u['alive']:
            continue
        i = int(a[1:])
        kind = u['t']
        before = prev_allies.get(a)
        lost = min(1., (before['hp'] - u['hp'] - u['sh']) / sum(MAX[kind])) if before else 0.
        legal = obs['legal'][a]
        near = sorted((math.dist(u['pos'], v['pos']), e, v) for e, v in foes.items())
        hit_me = [n for n in near if strikes(n[2]['t'], kind, n[0])]
        hit_them = [n for n in near if strikes(kind, n[2]['t'], n[0])]
        has_legal = bool(legal[6:].any())
        nearest = near[0] if near else None
        toward, ntype, nhp = 0., [0., 0., 0.], 1.
        if nearest:
            _, e, v = nearest
            ntype = onehot(v['t'])
            nhp = frac(v)
            old = prev_foes.get(e)
            if old:
                step = (v['pos'][0] - old['pos'][0], v['pos'][1] - old['pos'][1])
                to_me = (u['pos'][0] - old['pos'][0], u['pos'][1] - old['pos'][1])
                norm = math.hypot(*step) * math.hypot(*to_me)
                toward = (step[0] * to_me[0] + step[1] * to_me[1]) / norm if norm > .01 else 0.
        base = int(orders[i])
        base_onehot = [0.] * N_ACT
        base_onehot[base] = 1.
        own = onehot(kind) + [u['hp'] / MAX[kind][0], u['sh'] / MAX[kind][1], min(u['cd'] or 0., 30.) / 30., float((u['cd'] or 0.) <= 8),
                     u['pos'][0] / 32., u['pos'][1] / 32., min(1., min(u['pos'][0], u['pos'][1], 32. - u['pos'][0], 32. - u['pos'][1]) / 4.), lost,
                     min(3, len(hit_me)) / 3., min(3, len(hit_them)) / 3., float(has_legal), float(bool(hit_them) and not has_legal),
                     min(1., nearest[0] / 16.) if nearest else 1.] + ntype + [(toward + 1.) / 2., nhp, beat / 60.]
        enemies = []
        for slot in range(N_ENEMY):
            e = 'e%d' % slot
            v = foes.get(e)
            if v is None:
                enemies += [0.] * F_ENEMY
                continue
            old = prev_foes.get(e)
            tw, dh, seen = 0., 0., 0.
            if old:
                seen = 1.
                step = (v['pos'][0] - old['pos'][0], v['pos'][1] - old['pos'][1])
                to_me = (u['pos'][0] - old['pos'][0], u['pos'][1] - old['pos'][1])
                norm = math.hypot(*step) * math.hypot(*to_me)
                tw = (step[0] * to_me[0] + step[1] * to_me[1]) / norm if norm > .01 else 0.
                dh = min(1., max(0., frac_total(old['hp'], old['t']) - frac(v)))
            dist = math.dist(u['pos'], v['pos'])
            enemies += [1.] + onehot(v['t']) + [frac(v), (v['pos'][0] - u['pos'][0]) / 16., (v['pos'][1] - u['pos'][1]) / 16., dist / 16.,
                       float(strikes(v['t'], kind, dist)), float(bool(legal[6 + slot])), (tw + 1.) / 2., dh, seen]
        mates = []
        others = [b for b in ids if b != a]
        mates_legal = mates_lost = 0.
        for b in others:
            w = obs['allies'][b]
            if not w['alive']:
                mates += [0.] * F_MATE
                continue
            k = int(b[1:])
            wb = prev_allies.get(b)
            wlost = min(1., (wb['hp'] - w['hp'] - w['sh']) / sum(MAX[w['t']])) if wb else 0.
            mates_lost += wlost
            wlegal = bool(obs['legal'][b][6:].any())
            mates_legal += wlegal
            wb_onehot = [0.] * N_ACT
            wb_onehot[int(orders[k])] = 1.
            mates += [1.] + onehot(w['t']) + [frac(w), min(w['cd'] or 0., 30.) / 30., float((w['cd'] or 0.) <= 8),
                      (w['pos'][0] - u['pos'][0]) / 16., (w['pos'][1] - u['pos'][1]) / 16., math.dist(u['pos'], w['pos']) / 16., float(wlegal)] + wb_onehot
        cur[i] = own + team + enemies + mates
        compact[i] = base_onehot + [lost, float(bool(hit_me)), float(bool(hit_them)), float(has_legal), mates_legal / 4.,
                                    min(1., mates_lost), min(1., d_foe), len(foes) / 5., 1.]
    if variant == 'memless':
        return cur, alive, compact
    past = np.zeros((K_HIST, 5, F_HIST), np.float32)   # oldest first, zero before the game has a history
    if tracker.window:
        recent = np.stack(tracker.window)
        past[K_HIST - len(recent):] = recent
    if variant == 'histshuf':
        # diagnostic control: the same frames in an order that changes from beat to beat, so position carries no recency
        past = past[np.random.default_rng(obs['beat'] * 7919 + 13).permutation(K_HIST)].copy()
    return np.concatenate([cur, past.transpose(1, 0, 2).reshape(5, K_HIST * F_HIST)], 1), alive, compact
