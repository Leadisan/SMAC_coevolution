"""Executable public-state P0_INTERCEPT adapter (upper_p0_contract.md).

Conservative ambiguity handling: the document's B selection can choose s, but
E1 forbids commanding s. That binding is declined (and exposed in rejection),
instead of silently changing its deterministic selection or overriding E1.
The generic adapter API supports overlapping B/s for an explicit future P1.
"""
import math
import numpy as np

from .contracts import Binding, ContractHistory, ExitDecision

RANGE = {73: .1, 74: 6., 4: 7.}
RADIUS = {73: .5, 74: .625, 4: 1.}
LIMIT = {73: 2., 74: 6., 4: 7.}
STEP = {73: 1.12, 74: 1.48, 4: 1.12}


def distance(a, b):
    return math.dist(a['position'], b['position'])


def reach(a, b):
    return RANGE[a['unit_type_id']] + RADIUS[a['unit_type_id']] + RADIUS[b['unit_type_id']]


def intercept_point(e, s):
    ex, ey = e['position']
    sx, sy = s['position']
    d = max(distance(e, s), 1e-9)
    scale = min(1.2, d/2) / d
    return ex + scale*(sx-ex), ey + scale*(sy-ey)


def on_line(a, e, s, width=1.):
    p, q, x = np.asarray(e['position']), np.asarray(s['position']), np.asarray(a['position'])
    vector = q-p
    d2 = float(vector @ vector)
    if d2 < 1e-9:
        return False
    along = float((x-p) @ vector) / d2
    return 0 <= along <= 1 and np.linalg.norm(x-(p+along*vector)) <= width


def crosses_past_enemy(origin, destination, e, s):
    """E4: reject a proposed step from s's side of e across the perpendicular through e."""
    enemy = np.asarray(e['position'], dtype=float)
    toward = np.asarray(s['position'], dtype=float) - enemy
    before = (np.asarray(origin) - enemy) @ toward
    after = (np.asarray(destination) - enemy) @ toward
    return before >= 0. and after < 0.


def moves(state, actor):
    u = state['allies'][actor]
    xy = np.asarray(u['position'], dtype=float)
    for action, candidate in state['movement_candidates'].get(actor, {}).items():
        vector = np.asarray(candidate['destination'], dtype=float)-xy
        length = np.linalg.norm(vector)
        if length > 1e-9:
            yield int(action), xy + vector / length * min(length, STEP[u['unit_type_id']])


def can_attack(state, a, e):
    return bool(state['relations'].get(a, {}).get(e, {}).get('smac_attack_available', False))


def can_reach_next(state, a, e):
    if can_attack(state, a, e):
        return True
    u, v = state['allies'][a], state['visible_enemies'][e]
    return any(math.dist(pos, v['position']) <= LIMIT[u['unit_type_id']] for _, pos in moves(state, a))


def centroid(state):
    return np.mean([u['position'] for u in state['allies'].values() if u['alive']], axis=0)


def charging(previous, current, enemy, protected):
    if previous is None:
        return False
    old = previous['visible_enemies'].get(enemy)
    e, s = current['visible_enemies'].get(enemy), current['allies'].get(protected)
    if (old is None or e is None or s is None or not s['alive']
            or not old.get('alive', True) or not e.get('alive', True)):
        return False
    if e['unit_type_id'] != 73 or s['unit_type_id'] != 74 or not reach(e,s)+.4 < distance(e,s) <= 6.:
        return False
    delta = np.asarray(e['position'])-np.asarray(old['position'])
    toward = np.asarray(s['position'])-np.asarray(old['position'])
    norm = np.linalg.norm(delta)
    denom = norm * np.linalg.norm(toward)
    return norm >= .3 and denom > 0 and float(delta @ toward) / denom >= .6


class P0Intercept:
    contract_id = 'P0_INTERCEPT'

    def __init__(self):
        self.reset()

    def reset(self):
        self.history = ContractHistory()
        self.rejection = None

    def try_bind(self, step, state, history):
        self.history = history
        self.rejection = None
        live = {a:u for a,u in state['allies'].items() if u['alive']}
        stalkers = [a for a,u in live.items() if u['unit_type_id'] == 74]
        zealots = [a for a,u in live.items() if u['unit_type_id'] == 73]
        if not stalkers or not zealots or history.base_action is None:
            return None
        enemies = state['visible_enemies']
        candidates = [e for e in enemies if any(charging(history.previous_state,state,e,s) for s in stalkers)]
        if not candidates:
            return None
        eid = min(candidates, key=lambda e:(min(distance(enemies[e],live[s]) for s in stalkers),int(e[1:])))
        e = enemies[eid]
        sid = min(stalkers, key=lambda s:(distance(e,live[s]),int(s[1:])))
        s = live[sid]
        point = intercept_point(e,s)
        aid = min(zealots, key=lambda a:(math.dist(live[a]['position'],point),int(a[1:])))
        a = live[aid]
        if math.dist(a['position'],point) > 3.4:
            return None
        choices = [b for b,u in live.items() if u['unit_type_id'] in (74,4)
                   and u.get('weapon_cooldown_loops') is not None and u['weapon_cooldown_loops'] <= 12
                   and can_reach_next(state,b,eid)]
        if not choices:
            return None
        bid = min(choices,key=lambda b:(not can_attack(state,b,eid),live[b]['weapon_cooldown_loops'],
                                       distance(live[b],e),int(b[1:])))
        if not any(x.get('alive',True) and distance(s,x) <= reach(s,x) for x in enemies.values()):
            return None
        if on_line(a,e,s) or e['health']+e['shield'] <= 30 or math.dist(point,centroid(state)) > 5:
            return None
        base = int(history.base_action[int(aid[1:])])
        target = enemies.get(f'e{base-6}') if base >= 6 else None
        if target is not None and distance(a,target) <= reach(a,target):
            return None
        if bid == sid:
            # Report an E1 conflict only when all the other startup conditions hold.
            self.rejection = 'P0_B_equals_s_conflicts_with_E1'
            return None
        return Binding(units=(int(aid[1:]),int(bid[1:])),target_enemy=eid,protect_ally=sid,
                       contract_id=self.contract_id,min_steps=0,max_steps=6,started_at=step)

    def check_exit(self, step, state, binding):
        aid,bid = (f'u{i}' for i in binding.units)
        eid,sid = binding.target_enemy,binding.protect_ally
        if state.get('terminal',False):
            return ExitDecision('hard','episode_end')
        if eid not in state['visible_enemies']:
            return ExitDecision('hard','target_not_visible')
        if not state['visible_enemies'][eid].get('alive',True):
            return ExitDecision('hard','target_dead')
        for unit, reason in ((aid,'interceptor_dead'),(bid,'support_dead'),(sid,'protected_dead')):
            if not state['allies'].get(unit,{}).get('alive',False):
                return ExitDecision('hard',reason)
        if step-binding.started_at >= binding.max_steps:
            return ExitDecision('hard','max_steps')
        a,e,s = state['allies'][aid],state['visible_enemies'][eid],state['allies'][sid]
        point = intercept_point(e,s)
        if math.dist(point,centroid(state)) > 5:
            return ExitDecision('hard','intercept_point_too_far')
        memory = binding.memory
        if memory.get('last_checked') != step:
            old = (self.history.previous_state or {}).get('allies',{}).get(aid)
            action = self.history.previous_exec_action
            stalled = (step > binding.started_at and old is not None and action is not None
                       and 2 <= action[binding.units[0]] <= 5
                       and math.dist(old['position'],a['position']) < .3)
            memory['blocked'] = memory.get('blocked',0)+1 if stalled else 0
            available = can_reach_next(state,bid,eid)
            memory['no_support'] = 0 if available else memory.get('no_support',0)+1
            memory['last_checked'] = step
        if memory.get('blocked',0) >= 2:
            return ExitDecision('hard','no_feasible_route')
        if math.dist(a['position'],point) <= .6 and distance(a,e) <= reach(a,e):
            memory['engaged'] = True
        binding.allow_termination = not memory.get('engaged', False)
        if binding.allow_termination:
            # T1 refers to the section 2 charge predicate, existential over surviving stalkers.
            # Roles e and s stay bound even if the enemy's motion is toward another stalker.
            if not any(charging(self.history.previous_state,state,eid,k) for k in state['allies']):
                return ExitDecision('soft','charge_stopped')
            if memory.get('no_support',0) >= 2:
                return ExitDecision('soft','support_unreachable')
        return None

    def action_mask(self, step, state, binding, legal):
        aid,bid = (f'u{i}' for i in binding.units)
        eid,sid = binding.target_enemy,binding.protect_ally
        a,b,e,s = state['allies'][aid],state['allies'][bid],state['visible_enemies'][eid],state['allies'][sid]
        point = intercept_point(e,s)
        masks = np.zeros((2,11),bool)
        attack = 6+int(eid[1:])
        masks[0,attack] = True
        if not binding.memory.get('engaged'):
            masks[0,1] = True
            old_gap = math.dist(a['position'],point)
            if old_gap > .6:
                for action,destination in moves(state,aid):
                    if (math.dist(destination,point) <= old_gap+.05
                            and not crosses_past_enemy(a['position'],destination,e,s)):
                        masks[0,action] = True
        masks[1,attack] = True
        ready = b.get('weapon_cooldown_loops') is not None and b['weapon_cooldown_loops'] <= 4
        if not (ready and can_attack(state,bid,eid)) and not binding.memory.get('engaged'):
            masks[1,1] = True
            if not can_attack(state,bid,eid):
                for action,destination in moves(state,bid):
                    if math.dist(destination,e['position']) < distance(b,e):
                        masks[1,action] = True
        return masks & legal[list(binding.units)]
