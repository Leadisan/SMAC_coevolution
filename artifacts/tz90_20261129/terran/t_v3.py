"""G-10: four independently ablatable, public-state Medivac-mirror candidates.

These are hypotheses, not a measured win-rate improvement. All-off delegates
exactly to the frozen t_v2 conflict_only/intercept/no-FM baseline. No training,
environment launch, mutable native globals, or enemy hidden state is used.
"""
import math
from pathlib import Path
import sys

HERE = Path(__file__).resolve().parent
if str(HERE) not in sys.path:
    sys.path.insert(0, str(HERE))
from t_v2 import TerranPolicy as Previous
from artifacts.protoss95_glm_20261125.rl_v3.fm_runtime import legal_mask, validate_actions

BASE_VARIANT = 'medfix=conflict_only,spreadfix=intercept,fm=off'
GROUND = (48, 51)
MOVES = (2, 3, 4, 5)


def parse(variant=''):
    cfg = dict(medfix='conflict_only', spreadfix='intercept', fm='off',
               firstkill='off', save_marine='off', med_prio='off',
               spread_cohere='off', save_hp=22.0, save_max_units=1)
    seen = set()
    for field in variant.split(','):
        if not field.strip():
            continue
        if field.count('=') != 1:
            raise ValueError('expected comma-separated key=value parameters')
        key, value = (x.strip() for x in field.split('=', 1))
        if key not in cfg or key in seen:
            raise ValueError('unknown or duplicate t_v3 parameter: ' + key)
        seen.add(key)
        if key == 'save_hp':
            cfg[key] = float(value)
        elif key == 'save_max_units':
            cfg[key] = int(value)
        else:
            cfg[key] = value
    for key in ('firstkill', 'save_marine', 'spread_cohere'):
        if cfg[key] not in ('off', 'on'):
            raise ValueError('invalid ' + key)
    if cfg['med_prio'] not in ('off', 'marine_save'):
        raise ValueError('invalid med_prio')
    if (cfg['medfix'], cfg['spreadfix'], cfg['fm']) != ('conflict_only', 'intercept', 'off'):
        raise ValueError('t_v3 freezes medfix=conflict_only,spreadfix=intercept,fm=off')
    if not math.isfinite(cfg['save_hp']) or not 0 < cfg['save_hp'] <= 45:
        raise ValueError('save_hp must be finite and in (0,45]')
    if not 0 <= cfg['save_max_units'] <= 5:
        raise ValueError('save_max_units must be in [0,5]')
    return cfg


def _idx(key):
    return int(key[1:])


def _live(state, types):
    return {k: u for k, u in state['allies'].items()
            if u.get('alive', False) and u.get('unit_type_id') in types}


def _foes(state):
    return {k: u for k, u in state['visible_enemies'].items()
            if u.get('alive', True) and u['health'] > 0 and u['unit_type_id'] in GROUND}


def _radius(unit):
    return float(unit.get('radius', {48: .375, 51: .5625, 54: .75}[unit['unit_type_id']]))


def _reach(shooter, target):
    return (5.0 if shooter['unit_type_id'] == 48 else 6.0) + _radius(shooter) + _radius(target)


def _damage(shooter, target):
    # Native zero-upgrade mirror stats; no guessed enemy cooldown/command/energy.
    if shooter['unit_type_id'] == 48:
        return 5.0 if target['unit_type_id'] == 51 else 6.0
    return 19.0 if target['unit_type_id'] == 51 else 10.0


def _cd(unit):
    value = unit.get('weapon_cooldown_loops')
    return float(value) if value is not None and math.isfinite(float(value)) else math.inf


def _threats(state, key, position=None):
    unit = state['allies'][key]
    pos = unit['position'] if position is None else position
    return {e: v for e, v in _foes(state).items()
            if math.dist(pos, v['position']) <= _reach(v, unit) + 1e-8}


def _pressured(state, key):
    return bool(_threats(state, key)) or state['allies'][key].get('health_lost_since_previous_decision', 0) > 0


def _endpoints(state, key, mask):
    """One decision beat: command destination is NOT the reached position."""
    unit = state['allies'][key]
    origin = unit['position']
    step = 1.25 if unit['unit_type_id'] == 54 else 1.125
    for action, candidate in sorted(state['movement_candidates'].get(key, {}).items()):
        action = int(action)
        if action not in MOVES or not mask[_idx(key), action]:
            continue
        destination = candidate['destination']
        distance = math.dist(origin, destination)
        if distance <= 1e-8:
            continue
        scale = min(step, distance) / distance
        yield action, tuple(origin[j] + (destination[j] - origin[j]) * scale for j in (0, 1))


def _centroid(units):
    return tuple(sum(u['position'][j] for u in units.values()) / len(units) for j in (0, 1))


def _core(units):
    """Densest nearby ground cluster, so one isolated scout cannot drag the core."""
    anchor = min(units, key=lambda k: (
        -sum(math.dist(units[k]['position'], u['position']) <= 3.2 for u in units.values()),
        sum(math.dist(units[k]['position'], u['position']) for u in units.values()), _idx(k)))
    group = {k: u for k, u in units.items() if math.dist(u['position'], units[anchor]['position']) <= 3.2}
    return group, _centroid(group)


class TerranPolicy:
    needs_base = True

    def __init__(self, variant=''):
        self.cfg = parse(variant)
        self.inner = Previous(BASE_VARIANT)
        self.telemetry = {}

    def _only_finisher(self, state, key, mask, acts):
        unit = state['allies'][key]
        if _cd(unit) > 4:
            return False
        ground = _live(state, GROUND)
        for e, target in _foes(state).items():
            action = 6 + _idx(e)
            if not mask[_idx(key), action] or _damage(unit, target) < target['health']:
                continue
            alternatives = [k for k, u in ground.items() if k != key and _cd(u) <= 4
                            and (acts[_idx(k)] >= 6 or acts[_idx(k)] == 1)
                            and mask[_idx(k), action] and _damage(u, target) >= target['health']]
            if not alternatives:
                return True
        return False

    def _save(self, state, acts, mask, meds):
        saved = set()
        support = {k: u for k, u in meds.items() if u.get('energy', 1.0) > 0}
        if not support:
            return saved
        candidates = [k for k, u in _live(state, (48,)).items()
                      if u['health'] <= self.cfg['save_hp'] and _pressured(state, k)]
        for key in sorted(candidates, key=lambda k: (state['allies'][k]['health'], _idx(k))):
            if len(saved) >= self.cfg['save_max_units']:
                break
            unit = state['allies'][key]
            if self._only_finisher(state, key, mask, acts):
                continue
            foes = _foes(state)
            if not foes:
                continue
            origin = unit['position']
            d0 = min(math.dist(origin, v['position']) for v in foes.values())
            m0 = min(math.dist(origin, v['position']) for v in support.values())
            if m0 > 6.0:
                continue
            threat_count = len(_threats(state, key))
            choices = []
            for action, end in _endpoints(state, key, mask):
                distance = min(math.dist(end, v['position']) for v in foes.values())
                med_distance = min(math.dist(end, v['position']) for v in support.values())
                count = len(_threats(state, key, end))
                if distance <= d0 + .1 or count > threat_count or med_distance > min(6., max(4., m0 + .25)):
                    continue
                choices.append((count, -(distance - d0) + .35 * med_distance, action))
            if choices:
                acts[_idx(key)] = min(choices)[-1]
                saved.add(key)
        self.telemetry['saved_marines'] = sorted(saved)
        return saved

    def _cohere(self, state, acts, mask):
        recalled = set()
        if not self.inner.inner.is_spread:
            return recalled
        ground = _live(state, GROUND)
        for key, unit in sorted(ground.items()):
            others = {k: u for k, u in ground.items() if k != key}
            if unit['unit_type_id'] != 51 or not others or len(_threats(state, key)) < 2:
                continue
            origin = unit['position']
            if min(math.dist(origin, u['position']) for u in others.values()) <= 3.2:
                continue
            cluster, target = _core(others)
            incoming = any(action == acts[_idx(k)] and math.dist(end, origin) < math.dist(u['position'], origin) - .1
                           for k, u in others.items() for action, end in _endpoints(state, k, mask))
            if len(cluster) < 2 and not incoming:
                continue
            current = math.dist(origin, target)
            count = len(_threats(state, key))
            choices = [(math.dist(end, target), len(_threats(state, key, end)), action)
                       for action, end in _endpoints(state, key, mask)
                       if math.dist(end, target) < current - .1 and len(_threats(state, key, end)) <= count]
            if choices:
                acts[_idx(key)] = min(choices)[-1]
                recalled.add(key)
        self.telemetry['recalled_marauders'] = sorted(recalled)
        return recalled

    @staticmethod
    def _healing_per_beat(state, target):
        # Only visible enemy healers; no hidden energy or actual healing order.
        # Multiple healers cannot stack on one patient. This is a ranking proxy.
        return 4.5 if any(v['unit_type_id'] == 54 and v.get('alive', True)
                          and math.dist(v['position'], target['position']) <= 4.0
                          for v in state['visible_enemies'].values()) else 0.0

    def _kill_beats(self, state, enemy, shooters, acts, mask):
        target = state['visible_enemies'][enemy]
        shots = []
        for key, unit in shooters.items():
            distance = math.dist(unit['position'], target['position'])
            # Near support contributes only when its actual move approaches this target.
            moving = acts[_idx(key)] in MOVES
            if moving or not mask[_idx(key), 6 + _idx(enemy)]:
                approaching = any(action == acts[_idx(key)] and math.dist(end, target['position']) < distance - .1
                                  for action, end in _endpoints(state, key, mask))
                if not approaching or distance > _reach(unit, target) + 1.125:
                    continue
            cooldown = _cd(unit)
            if not math.isfinite(cooldown):
                continue
            arrival = max(int(moving), math.ceil(cooldown / 8),
                          math.ceil(max(0., distance - _reach(unit, target)) / 1.125))
            period = 2 if unit['unit_type_id'] == 48 else 3
            shots.append((arrival, period, _damage(unit, target)))
        hp = target['health']
        heal = self._healing_per_beat(state, target)
        for beat in range(25):
            if beat:
                hp = min(target['max_health'], hp + heal)
            hp -= sum(damage for first, period, damage in shots if beat >= first and (beat - first) % period == 0)
            if hp <= 0:
                return beat
        return math.inf

    def _focus(self, state, acts, mask, protected):
        ground, foes = _live(state, GROUND), _foes(state)
        # Do not steal gather/escape commands, even if their mask permits shooting.
        shooters = {k: u for k, u in ground.items() if k not in protected
                    and (acts[_idx(k)] >= 6 or (acts[_idx(k)] == 1 and _cd(u) <= 4))
                    and any(mask[_idx(k), 6 + _idx(e)] for e in foes)}
        if not shooters:
            return
        nearby = {k: u for k, u in ground.items() if k not in protected
                  and not (u['unit_type_id'] == 48 and u['health'] <= self.cfg['save_hp'] and acts[_idx(k)] in MOVES)}
        ranking = sorted(foes, key=lambda e: (
            self._kill_beats(state, e, nearby, acts, mask), foes[e]['unit_type_id'] != 48,
            foes[e]['health'] / foes[e]['max_health'], _idx(e)))
        reserved = {e: 0. for e in foes}
        assignments = {}
        # Ready small shots first, reducing avoidable overkill; cooling orders do
        # not claim immediate damage and cannot make a live target look dead.
        for key in sorted(shooters, key=lambda k: (_cd(shooters[k]), shooters[k]['unit_type_id'] != 48, _idx(k))):
            unit = shooters[key]
            available = [e for e in ranking if mask[_idx(key), 6 + _idx(e)]]
            uncovered = [e for e in available if reserved[e] < foes[e]['health']]
            if not uncovered:
                continue  # No invented STOP-to-hold-fire semantics; keep the legal baseline.
            target = uncovered[0]
            acts[_idx(key)] = 6 + _idx(target)
            assignments[key] = target
            if _cd(unit) <= 4:
                reserved[target] += _damage(unit, foes[target])
        self.telemetry['focus_targets'] = assignments
        self.telemetry['reserved_dmg'] = reserved
        self.telemetry['target_ranking'] = ranking

    def _medical(self, state, acts, mask, meds):
        ground = _live(state, GROUND)
        if not ground:
            return
        maps = {m: {v['target']: int(a) for a, v in state.get('heal_candidates', {}).get(m, {}).items()
                    if v['target'] in ground and ground[v['target']]['health'] < ground[v['target']]['max_health']
                    and mask[_idx(m), int(a)]}
                for m in meds}
        critical = {k for k, u in ground.items() if u['unit_type_id'] == 48 and u['health'] <= 26 and _pressured(state, k)}
        assigned = set()
        assignment = {}
        _, center = _core(ground)
        foes = _foes(state)
        rear = None
        if foes:
            enemy_center = _centroid(foes)
            delta = tuple(center[j] - enemy_center[j] for j in (0, 1))
            norm = math.hypot(*delta)
            if norm > 1e-8:
                rear = tuple(center[j] + 1.8 * delta[j] / norm for j in (0, 1))
        for medic in sorted(meds, key=lambda m: (len(maps[m]), _idx(m))):
            choices = [k for k in maps[medic] if k not in assigned]
            current = next((k for k, a in maps[medic].items() if a == acts[_idx(medic)]), None)
            if choices:
                endangered = sorted((k for k in choices if k in critical), key=lambda k: (ground[k]['health'], _idx(k)))
                keep = current in choices
                if endangered and (not keep or (ground[current]['unit_type_id'] == 51 and ground[current]['health'] > 60)
                                   or (ground[current]['unit_type_id'] == 48 and ground[current]['health'] > ground[endangered[0]]['health'])):
                    patient = endangered[0]
                elif keep:
                    patient = current
                else:
                    patient = min(choices, key=lambda k: (ground[k]['health'] / ground[k]['max_health'], _idx(k)))
                acts[_idx(medic)] = maps[medic][patient]
                assigned.add(patient)
                assignment[medic] = patient
                continue
            # Empty/duplicate patient set: never issue a second AlreadyTargeted
            # heal. No visible threat direction means preserve non-healing order.
            if current is not None:
                acts[_idx(medic)] = 1
            if rear is not None:
                origin = meds[medic]['position']
                options = [(math.dist(end, rear), action) for action, end in _endpoints(state, medic, mask)
                           if math.dist(end, rear) < math.dist(origin, rear) - .1]
                acts[_idx(medic)] = min(options)[1] if options else 1
        self.telemetry['heal_targets'] = assignment
        self.telemetry['medical_rear_point'] = rear

    def act(self, state, base):
        baseline, tag = self.inner.act(state, base)
        # Preserve original state machine and exact all-off outputs/tags.
        self.telemetry = {'changes': [], 'baseline_tag': tag}
        meds = _live(state, (54,))
        enabled = any(self.cfg[k] != 'off' for k in ('firstkill', 'save_marine', 'med_prio', 'spread_cohere'))
        if not enabled or not self.inner.inner.has_med or not meds:
            return baseline, tag
        mask = legal_mask(state)
        acts = list(baseline)
        protected = set()
        if self.cfg['save_marine'] == 'on':
            protected.update(self._save(state, acts, mask, meds))
        if self.cfg['spread_cohere'] == 'on':
            protected.update(self._cohere(state, acts, mask))
        if self.cfg['firstkill'] == 'on':
            self._focus(state, acts, mask, protected)
        if self.cfg['med_prio'] == 'marine_save':
            self._medical(state, acts, mask, meds)
        validate_actions(acts, mask)
        self.telemetry['changes'] = [dict(unit=f'u{i}', before=int(old), after=int(new))
                                     for i, (old, new) in enumerate(zip(baseline, acts)) if old != new]
        return acts, 't_v3' if self.telemetry['changes'] else tag


def make_policy(variant=''):
    return TerranPolicy(variant)
