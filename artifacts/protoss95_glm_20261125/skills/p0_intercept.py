"""P0_INTERCEPT: the upper-layer contract (upper_p0_contract.md, sections 1-6) as a state machine over public observations.

The contract decides when the two-person skill runs, who is bound, which orders the executor may give on each beat
and when the skill ends. It never chooses an order itself: an executor is asked to pick one order for 甲 and one for
乙 out of the allowed sets. Everything here reads public observations only (our units, visible enemies, which actions
are legal), so it can run inside a game and also over a recorded game.

    c = P0InterceptContract()
    view = observe(state)                       # inside a game; observe_row(row) when reading a recorded game
    out = c.step(view, g_orders, choose)        # choose(view, roles, allowed_a, allowed_b) -> (order_a, order_b)
    c.remember(view)                            # once per beat, after step
    out['orders']   the five orders to execute: G's outside the skill, the executor's for 甲 and 乙 inside it
    out['info']     what happened on this beat (the raw material of the capability table, section 7)

    c.qualify(view, g_orders)                   # the start conditions only: (roles, None) or (None, first condition that fails)

Notation follows the contract. Unit types: zealot 73, stalker 74, colossus 4. Actions: 1 stop, 2/3/4/5 north/south/
east/west, 6+j attack enemy j.
"""
from collections import Counter
import math

RANGE = {73: .1, 74: 6., 4: 7.}                 # weapon range by type, edge to edge
RADIUS = {73: .5, 74: .625, 4: 1.}
LIMIT = {73: 2., 74: 6., 4: 7.}                 # centre distance within which the game accepts an attack order
STEP = {73: 1.12, 74: 1.48, 4: 1.12}            # distance moved in one beat
DIRS = {2: (0., 1.), 3: (0., -1.), 4: (1., 0.), 5: (-1., 0.)}
ZEALOT, STALKER, COLOSSUS = 73, 74, 4
STOP = 1
READY, READY_SOON = 4., 12.                     # fires this beat if stopped / ready by the next beat
LOW, HIGH, COS, MOVED = 1.625, 6., .6, .3       # charging: LOW < dist(e, s) <= HIGH, cos >= COS, moved >= MOVED
AHEAD, REACH, NEAR, LINE = 1.2, 3.4, .6, 1.     # block point 1.2 ahead of e; a zealot within 3.4 can take it; arrived within 0.6
TARGET_HP, CENTROID, PAST = 30., 5., .3
MAX_BEATS, STUCK = 6, 2
VIOLATIONS = ('E1', 'E2', 'E3', 'E4', 'E5', 'mask')


def dist(p, q):
    return math.hypot(p[0] - q[0], p[1] - q[1])


def reach(attacker, target):
    """Centre distance within which attacker's weapon reaches target: weapon range plus both radii."""
    return RANGE[attacker] + RADIUS[attacker] + RADIUS[target]


def shift(p, direction, length):
    return (p[0] + direction[0] * length, p[1] + direction[1] * length)


def total(u):
    return u['hp'] + u['shield']


def living(view, kind=None):
    return sorted(i for i, u in view['ally'].items() if u['alive'] and (kind is None or u['type'] == kind))


def visible(view, kind=None):
    return sorted(j for j, e in view['enemy'].items() if kind is None or e['type'] == kind)


def can_attack(view, i, j):
    return view['attack'].get((i, j), False)


def can_step_attack(view, i, j):
    u = view['ally'][i]
    return any(dist(shift(u['pos'], d, STEP[u['type']]), view['enemy'][j]['pos']) <= LIMIT[u['type']] for d in DIRS.values())


def block_point(e, s):
    """One melee reach in front of the charging zealot, on its way to the stalker."""
    d = dist(e, s)
    if d <= .5:
        return e
    ahead = min(AHEAD, d / 2)
    return (e[0] + (s[0] - e[0]) / d * ahead, e[1] + (s[1] - e[1]) / d * ahead)


def offset(p, a, b):
    """Where p sits relative to the segment a->b: (distance along it, distance sideways from it)."""
    line = dist(a, b)
    if line <= .5:
        return 0., 0.
    ux, uy = (b[0] - a[0]) / line, (b[1] - a[1]) / line
    return (p[0] - a[0]) * ux + (p[1] - a[1]) * uy, abs((p[0] - a[0]) * uy - (p[1] - a[1]) * ux)


def on_line(p, a, b):
    along, lateral = offset(p, a, b)
    return 0. <= along <= dist(a, b) and lateral <= LINE


def start_state(view, roles):
    """Section 7, 'start state': everything measured when the skill starts."""
    a, b, e, s = roles['a'], roles['b'], roles['e'], roles['s']
    epos, spos = view['enemy'][e]['pos'], view['ally'][s]['pos']
    return dict(d_es=dist(epos, spos), d_ab=dist(view['ally'][a]['pos'], roles['B']),
                lat=offset(view['ally'][a]['pos'], epos, spos)[1],
                b_ready=view['ally'][b]['cd'] is not None and view['ally'][b]['cd'] <= READY,
                b_now=can_attack(view, b, e), s_hp=total(view['ally'][s]), e_hp=total(view['enemy'][e]),
                zealots=len(living(view, ZEALOT)), cos=roles['cos'])


def centroid(view):
    ids = living(view)
    return (sum(view['ally'][i]['pos'][0] for i in ids) / len(ids), sum(view['ally'][i]['pos'][1] for i in ids) / len(ids))


def observe(state):
    """The public state of one beat, as the framework hands it to a skill."""
    ally = {int(a[1:]): dict(type=u['unit_type_id'], pos=(u['position'][0], u['position'][1]), hp=u['health'],
                             shield=u['shield'], cd=u.get('weapon_cooldown_loops'), alive=bool(u['alive']))
            for a, u in state['allies'].items()}
    enemy = {int(e[1:]): dict(type=v['unit_type_id'], pos=(v['position'][0], v['position'][1]), hp=v['health'],
                              shield=v['shield'])
             for e, v in state['visible_enemies'].items()}
    attack = {(int(a[1:]), int(e[1:])): bool(r['smac_attack_available'])
              for a, rel in state.get('relations', {}).items() for e, r in rel.items()}
    moves = {int(a[1:]): sorted(int(m) for m in cands) for a, cands in state.get('movement_candidates', {}).items()}
    return dict(beat=200 - state['steps_remaining'], ally=ally, enemy=enemy, attack=attack, moves=moves)


def observe_row(row):
    """The same view from one row of a recorded trace (allies: [type, position, health, shield, cooldown])."""
    ally = {int(a[1:]): dict(type=u[0], pos=(u[1][0], u[1][1]), hp=u[2], shield=u[3], cd=u[4], alive=True)
            for a, u in row['allies'].items()}
    enemy = {int(e[1:]): dict(type=v[0], pos=(v[1][0], v[1][1]), hp=v[2], shield=v[3]) for e, v in row['visible_enemies'].items()}
    attack = {(i, j): bool(row['masks'][i][6 + j]) for i in ally for j in enemy}
    moves = {i: [m for m in DIRS if row['masks'][i][m]] for i in ally}
    return dict(beat=row['step'] - 1 if isinstance(row.get('step'), int) else None, ally=ally, enemy=enemy, attack=attack, moves=moves)


class P0InterceptContract:
    """One instance per game. `finished` holds one record per ended trigger."""

    def __init__(self):
        self.prev = {}            # enemy j -> where it stood at the previous beat
        self.active = None
        self.finished = []
        self.blocked = Counter()  # beats with a charging enemy zealot at which a later start condition failed

    # ------------------------------------------------------------------ section 2: binding
    def charging(self, view, j):
        """(s, cos) if visible enemy zealot j is charging one of our stalkers on this beat, else None."""
        e, old = view['enemy'].get(j), self.prev.get(j)
        stalkers = living(view, STALKER)
        if e is None or e['type'] != ZEALOT or old is None or not stalkers:
            return None
        dx, dy = e['pos'][0] - old[0], e['pos'][1] - old[1]
        length = math.hypot(dx, dy)
        if length < MOVED:
            return None
        s = min(stalkers, key=lambda i: (dist(e['pos'], view['ally'][i]['pos']), i))
        if not LOW < dist(e['pos'], view['ally'][s]['pos']) <= HIGH:
            return None
        tx, ty = view['ally'][s]['pos'][0] - old[0], view['ally'][s]['pos'][1] - old[1]
        cos = (dx * tx + dy * ty) / (length * max(1e-9, math.hypot(tx, ty)))
        return (s, cos) if cos >= COS else None

    def bind(self, view):
        """Section 2. (roles, None), or (None, the first of C1 / C2 / C6 / C7 that fails)."""
        zealots, ranged = living(view, ZEALOT), [i for i in living(view) if view['ally'][i]['type'] in (STALKER, COLOSSUS)]
        if not zealots or not ranged or not any(view['ally'][i]['type'] == STALKER for i in ranged):
            return None, 'C1'
        found = []
        for j in visible(view, ZEALOT):
            charge = self.charging(view, j)
            if charge:
                found.append((dist(view['enemy'][j]['pos'], view['ally'][charge[0]]['pos']), j, charge[0], charge[1]))
        if not found:
            return None, 'C2 charger'
        _, e, s, cos = min(found)
        if total(view['enemy'][e]) <= TARGET_HP:
            return None, 'C6'
        block = block_point(view['enemy'][e]['pos'], view['ally'][s]['pos'])
        a = min(zealots, key=lambda i: (dist(view['ally'][i]['pos'], block), i))
        if dist(view['ally'][a]['pos'], block) > REACH:
            return None, 'C2 reach'
        able = [i for i in ranged if view['ally'][i]['cd'] is not None and view['ally'][i]['cd'] <= READY_SOON
                and (can_attack(view, i, e) or can_step_attack(view, i, e))]
        if not able:
            return None, 'C2 supporter'
        b = min(able, key=lambda i: (not can_attack(view, i, e), view['ally'][i]['cd'],
                                     dist(view['ally'][i]['pos'], view['enemy'][e]['pos']), i))
        if dist(block, centroid(view)) > CENTROID:
            return None, 'C7'
        return dict(a=a, b=b, e=e, s=s, B=block, cos=cos), None

    def qualify(self, view, g):
        """Sections 1 and 3: all seven start conditions, without starting anything."""
        roles, why = self.bind(view)
        if roles is None:
            if why not in ('C2 charger', 'C1'):
                self.blocked[why] += 1
            return None, why
        u = view['ally'][roles['a']]
        epos, spos = view['enemy'][roles['e']]['pos'], view['ally'][roles['s']]['pos']
        if not any(dist(spos, x['pos']) <= reach(STALKER, x['type']) for x in view['enemy'].values()):
            self.blocked['C3'] += 1
            return None, 'C3'
        if on_line(u['pos'], epos, spos):
            self.blocked['C4'] += 1
            return None, 'C4'
        order = g[roles['a']]
        if order >= 6:
            foe = view['enemy'].get(order - 6)
            if foe is not None and dist(u['pos'], foe['pos']) <= reach(ZEALOT, foe['type']):
                self.blocked['C5'] += 1
                return None, 'C5'
        return roles, None

    # ------------------------------------------------------------------ section 4: allowed orders
    def allowed_a(self, view, roles):
        """甲: moves that do not take it farther from the block point by more than 0.05; arrived (within 0.6) or engaged: stop or attack e."""
        i, u = roles['a'], view['ally'][roles['a']]
        hit = {6 + roles['e']} if can_attack(view, i, roles['e']) else set()
        if roles['engage'] or dist(u['pos'], roles['B']) <= NEAR:
            return {STOP} | hit
        epos, spos = view['enemy'][roles['e']]['pos'], view['ally'][roles['s']]['pos']
        here, along = dist(u['pos'], roles['B']), offset(u['pos'], epos, spos)[0]

        def allowed(m):
            end = shift(u['pos'], DIRS[m], STEP[u['type']])
            back = offset(end, epos, spos)[0]
            return dist(end, roles['B']) <= here + .05 and not (back < -PAST and back < along)   # never step backwards past e
        return {STOP} | hit | {m for m in view['moves'].get(i, ()) if m in DIRS and allowed(m)}

    def allowed_b(self, view, roles):
        """乙: must attack e when ready and allowed to; otherwise attack e if allowed, stop, or one step (only when e cannot be attacked now)."""
        i, u = roles['b'], view['ally'][roles['b']]
        hit = can_attack(view, i, roles['e'])
        if hit and u['cd'] is not None and u['cd'] <= READY:
            return {6 + roles['e']}
        allowed = {STOP} | ({6 + roles['e']} if hit else set())
        if not hit:
            allowed |= {m for m in view['moves'].get(i, ()) if m in DIRS}
        return allowed

    # ------------------------------------------------------------------ sections 4 and 5: exits
    def hard_exit(self, view):
        r = self.active
        if r['e'] not in view['enemy']:
            return 'X1'
        if not all(view['ally'].get(i, {}).get('alive') for i in (r['a'], r['b'], r['s'])):
            return 'X2'
        if r['k'] >= MAX_BEATS:
            return 'X3'
        u = view['ally'][r['a']]
        walking = r['orders'] and r['orders'][-1][0] in DIRS
        r['stuck'] = r['stuck'] + 1 if walking and dist(r['path'][-1], u['pos']) < MOVED else 0
        if r['stuck'] >= STUCK:
            return 'X4'
        if dist(block_point(view['enemy'][r['e']]['pos'], view['ally'][r['s']]['pos']), centroid(view)) > CENTROID:
            return 'X5'
        return None

    def soft_exit(self, view):
        r = self.active
        if not r['engage'] and (self.charging(view, r['e']) is None or self.charging(view, r['e'])[0] != r['s']):
            return 'T1'
        r['t2'] = 0 if can_attack(view, r['b'], r['e']) or can_step_attack(view, r['b'], r['e']) else r['t2'] + 1
        return 'T2' if r['t2'] >= 2 else None

    def track(self, view):
        """T3, arrival at the block point, time on the line, and the count of times e walked past 甲."""
        r = self.active
        u, e = view['ally'][r['a']], view['enemy'][r['e']]
        spos = view['ally'][r['s']]['pos']
        here = dist(u['pos'], r['B'])
        if not r['engage'] and here <= NEAR and dist(u['pos'], e['pos']) <= reach(ZEALOT, e['type']):
            r['engage'] = True
        if r['reach'] is None and here <= NEAR:
            r['reach'] = r['k'] - 1          # beats after the start
        along, lateral = offset(u['pos'], e['pos'], spos)
        if 0. <= along <= dist(e['pos'], spos) and lateral <= LINE:
            r['line'] += 1
        if along < -PAST and r['along'] >= -PAST:
            r['passed'] += 1                         # e walked past 甲 (or pushed past it): reported, not a violation
        r['along'] = along

    def close(self, reason, beats):
        r = self.active
        r['end'], r['beats'] = reason, beats
        self.finished.append(r)
        self.active = None

    # ------------------------------------------------------------------ one beat
    def step(self, view, g, choose):
        """g = G's five orders for this beat. Returns the orders to execute and what happened."""
        info = dict(on=0, g=[int(x) for x in g], blk=dict(self.blocked))
        orders = [int(x) for x in g]
        r = self.active
        if r is not None:
            reason = self.hard_exit(view)                 # X1-X5, checked before the beat counts
            if reason is not None:
                self.close(reason, r['k'])
                info.update(tid=r['id'], rea=reason, dur=r['k'], v=[r['viol'][k] for k in VIOLATIONS])
                return dict(orders=orders, info=info)
        else:
            roles, why = self.qualify(view, g)
            if roles is None:
                return dict(orders=orders, info=info)
            a, b, e, s = roles['a'], roles['b'], roles['e'], roles['s']
            self.active = r = dict(id=len(self.finished) + 1, t0=view['beat'], k=0, a=a, b=b, e=e, s=s, B=roles['B'],
                                   engage=False, reach=None, line=0, t2=0, stuck=0, passed=0, along=0., viol=Counter(), orders=[], given=[], path=[],
                                   start=start_state(view, roles))
        r['k'] += 1
        r['B'] = block_point(view['enemy'][r['e']]['pos'], view['ally'][r['s']]['pos'])
        self.track(view)                                 # arrival (0 = on the start beat), the line, T3, E4
        reason = self.soft_exit(view) if r['k'] >= 2 else None     # T1 / T2, not on the start beat
        if reason is not None:
            self.close(reason, r['k'] - 1)
            info.update(tid=r['id'], rea=reason, dur=r['k'] - 1, v=[r['viol'][k] for k in VIOLATIONS])
            return dict(orders=orders, info=info)
        allowed_a, allowed_b = self.allowed_a(view, r), self.allowed_b(view, r)
        order_a, order_b = choose(view, r, allowed_a, allowed_b)
        r['viol']['mask'] += (order_a not in allowed_a) + (order_b not in allowed_b)
        if order_a in DIRS:                          # E4 is judged on the order, not on where collisions push the body:
            epos, spos = view['enemy'][r['e']]['pos'], view['ally'][r['s']]['pos']      # an order that steps backwards past e
            ux, uy, step = DIRS[order_a], STEP[ZEALOT], view['ally'][r['a']]['pos']
            here = offset(step, epos, spos)[0]
            if offset(shift(step, ux, uy), epos, spos)[0] < -PAST and (ux[0] * (spos[0] - epos[0]) + ux[1] * (spos[1] - epos[1])) < 0:
                r['viol']['E4'] += 1
        w = view['ally'][r['b']]
        if w['cd'] is not None and w['cd'] <= READY and can_attack(view, r['b'], r['e']) and order_b != 6 + r['e']:
            r['viol']['E2'] += 1
        r['orders'].append((order_a, order_b))
        r['given'].append((int(g[r['a']]), int(g[r['b']])))
        r['path'].append(view['ally'][r['a']]['pos'])
        orders[r['a']], orders[r['b']] = order_a, order_b
        info.update(on=1, tid=r['id'], k=r['k'] - 1, a=r['a'], b=r['b'], e=r['e'], s=r['s'],
                    B=[round(r['B'][0], 3), round(r['B'][1], 3)], en=int(r['engage']),
                    r=-1 if r['reach'] is None else r['reach'], ol=r['line'], ps=r['passed'], v=[r['viol'][k] for k in VIOLATIONS])
        if r['k'] == 1:
            info['s0'] = {k: (round(v, 3) if isinstance(v, float) else v) for k, v in r['start'].items()}
        return dict(orders=orders, info=info)

    def remember(self, view):
        self.prev = {j: e['pos'] for j, e in view['enemy'].items()}
