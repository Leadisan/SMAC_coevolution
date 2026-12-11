"""Torch-free Zerg option shell around the immutable BEST_Z_EXPERT.

Only the anti-Baneling branch is gated. The copied CleanZergBase.act below has
three explicit instance-local gates; every other decision and its reservation
order is the frozen implementation. No eval/exec, global monkey patches, native
environment launch, or current/previous unused expert label enters the network.

A window ends BEFORE exit_step (the first handover decision). Loss of visibility
is not a confirmed kill. Scope radii are legacy THREAT thresholds (Hydra 3.8,
Ling 3.6), not collision radii. Recreate OptionTeam for every episode.
"""
from copy import deepcopy
import hashlib
import json
import math
from pathlib import Path
import sys
import numpy as np
from .paths import HERE, ROOT, configure_runtime
configure_runtime()
for _dependency_path in (ROOT/'SMAC_skills/skills', ROOT/'SMAC_skills/sc2_skill_adapter'):
    if str(_dependency_path) not in sys.path:
        sys.path.insert(0, str(_dependency_path))
from rl_v3.fm_runtime import legal_mask
from zerg_rl.features import FeatureBuilder
from artifacts.tz90_20261129.zerg.z_v1 import (
    CleanZergBase, ZergPolicy, EnemyTracker, LING, HYDRA, BANE, _towards, _endpoints)
from .rollout import masked_probabilities

BEST_Z_EXPERT = 'z_v1:base=clean,fm=on,fm_len=48,fm_moves=1,fm_thr=10.0'
COPIED_SOURCE_SHA256 = 'd8fd9a05ca8bdef252e36063acc56b174e60c8d11b7a3a2478a401e1968752da'


class _GatedCleanBase(CleanZergBase):
    def __init__(self):
        super().__init__(kite=True, muster=True)
        self.bane_units = set(range(5))
        self.suppress_ling_kite = False
        self.prioritize_damaged_bane = False

    def act(self, s, tracker: EnemyTracker):
        self.age += 1
        live = {k: u for k, u in s["allies"].items() if u["alive"]}
        foes = s["visible_enemies"]
        out = [0] * 5
        if not live:
            return out, "end"
        if self.is_spread is None:
            self._setup(s)

        # Check muster release
        if not self.assembled:
            pts = [u["position"] for u in live.values()]
            max_slot_err = max(math.dist(live[k]["position"], self.slots.get(k, self.anchor)) for k in live)
            shooters = sum(
                1 for k, u in live.items()
                if u["unit_type_id"] == HYDRA and any(s["relations"][k][e]["in_weapon_range"] for e in foes)
            )
            min_foe_d = min((s["relations"][k][e]["distance"] for k in live for e in foes), default=99.0)
            if (
                max_slot_err <= 2.6
                or self.age >= 16
                or len(live) <= 2
                or (shooters >= 2 and max_slot_err <= 5.5)
                or (min_foe_d <= 5.2 and max_slot_err <= 5.0)
            ):
                self.assembled = True

        # During spread muster: move to spaced slots, rescue isolated forward units, take safe ready Hydra shots
        if not self.assembled:
            for k, u in live.items():
                i = int(k[1:])
                pos = u["position"]
                uid = u["unit_type_id"]
                rel = s["relations"][k]
                slot = self.slots.get(k, self.anchor)
                near_allies = sum(1 for b, v in live.items() if b != k and math.dist(pos, v["position"]) <= 6.0)
                near_foes = [e for e, v in foes.items() if rel[e]["distance"] <= 7.2]
                near_banes = [e for e, v in foes.items() if v["unit_type_id"] == BANE and rel[e]["distance"] <= 4.8]

                # Isolated forward unit under threat MUST flee toward anchor immediately!
                if near_allies == 0 and (len(near_foes) >= 2 or near_banes):
                    out[i] = _towards(s, k, self.anchor)
                    continue
                # Safe ready Hydra shot enroute (snipe Banelings or free poke!)
                if uid == HYDRA and u["weapon_cooldown_loops"] <= 3.0 and foes and not near_banes:
                    legal = [e for e in foes if rel[e]["smac_attack_available"]]
                    in_r = [e for e in foes if rel[e]["in_weapon_range"]]
                    if legal:
                        tgt = min(legal, key=lambda e: (foes[e]["unit_type_id"] != BANE, foes[e]["health"], rel[e]["distance"]))
                        out[i] = 6 + int(tgt[1:])
                        continue
                    elif in_r:
                        out[i] = 1
                        continue
                if math.dist(pos, slot) <= 1.2:
                    out[i] = 1
                else:
                    out[i] = _towards(s, k, slot)
            return out, "z_muster"

        # === COMBAT PHASE ===
        if not foes:
            # Move cohesively toward search location (keeping spacing if Baneling roster)
            for k, u in live.items():
                out[int(k[1:])] = _towards(s, k, s["search_location"])
            return out, "z_search"

        # Identify enemy Banelings
        e_banes = {e: v for e, v in foes.items() if v["unit_type_id"] == BANE}
        hydras = {k: u for k, u in live.items() if u["unit_type_id"] == HYDRA}
        centroid = [
            sum(u["position"][0] for u in live.values()) / len(live),
            sum(u["position"][1] for u in live.values()) / len(live),
        ]

        # Global team focus-fire target selection (prevents Hydra split-fire!)
        # Score each enemy by: approaching Baneling priority, focus coverage, TTK, low HP
        def global_target_score(e):
            v = foes[e]
            t = v["unit_type_id"]
            # How many Hydras can shoot or almost shoot e?
            h_legal = sum(1 for k in hydras if s["relations"][k][e]["smac_attack_available"])
            h_reach = sum(1 for k in hydras if s["relations"][k][e]["in_weapon_range"])
            l_near = sum(
                1 for k, u in live.items()
                if u["unit_type_id"] == LING and s["relations"][k][e]["distance"] <= 3.0
            )
            min_d = min(s["relations"][k][e]["distance"] for k in live)
            hp = v["health"]
            # Approaching Baneling that Hydras can kill before impact = TOP PRIORITY!
            bane_bonus = 0.0
            if t == BANE and h_reach >= 1 and min_d <= 7.0:
                bane_bonus = -9.0 - 2.0 * h_legal
            return (
                0.065 * hp
                + 0.45 * min_d
                - 1.8 * h_legal
                - 0.9 * h_reach
                - 0.5 * l_near
                + bane_bonus
            )

        ranked_foes = sorted(foes.keys(), key=global_target_score)
        reserved_dmg = {e: 0.0 for e in foes}

        # Assign Hydralisks first (coordinated focus-fire & anti-Baneling / anti-Ling kite), then Lings, then Banes
        order = sorted(
            live.keys(),
            key=lambda k: (0 if live[k]["unit_type_id"] == HYDRA else 1 if live[k]["unit_type_id"] == LING else 2,
                           live[k]["weapon_cooldown_loops"], k),
        )

        for k in order:
            u = live[k]
            i = int(k[1:])
            uid = u["unit_type_id"]
            pos = u["position"]
            cd = u["weapon_cooldown_loops"]
            rel = s["relations"][k]
            legal = [e for e in foes if rel[e]["smac_attack_available"]]
            in_reach = [e for e in foes if rel[e]["in_weapon_range"]]

            # --- BANELING LOGIC ---
            if uid == BANE:
                # Score visible enemies by splash cluster value (avoid wasting on lone Baneling!)
                def bane_score(e):
                    v = foes[e]
                    d = rel[e]["distance"]
                    clump = sum(
                        (1.6 if w["unit_type_id"] == HYDRA else 1.25 if w["unit_type_id"] == LING else 0.35)
                        for w in foes.values()
                        if math.dist(v["position"], w["position"]) <= 2.65
                    )
                    # Bonus if target is pinned by allied Zergling
                    pinned = any(
                        b != k and live[b]["unit_type_id"] == LING and math.dist(live[b]["position"], v["position"]) <= 1.8
                        for b in live
                    )
                    return d - 2.5 * clump - 1.2 * pinned + (2.5 if v["unit_type_id"] == BANE else 0.0)
                if legal:
                    tgt = min(legal, key=bane_score)
                    out[i] = 6 + int(tgt[1:])
                else:
                    tgt = min(foes, key=bane_score)
                    out[i] = _towards(s, k, foes[tgt]["position"])
                continue

            # --- ANTI-BANELING EVASION & SPREAD (for Hydras and Lings) ---
            close_banes = [e for e in e_banes if rel[e]["distance"] <= (3.8 if uid == HYDRA else 3.6)]
            if self.kite and close_banes and i in self.bane_units:
                # If Hydra can literally kill the Baneling RIGHT NOW (cd<=2, legal, remaining hp<=12), SHOOT IT!
                killable_bane = [
                    e for e in close_banes
                    if uid == HYDRA and cd <= 2.0 and e in legal and foes[e]["health"] - reserved_dmg[e] <= 12.1
                ]
                if killable_bane:
                    tgt = killable_bane[0]
                    out[i] = 6 + int(tgt[1:])
                    reserved_dmg[tgt] += 12.0
                    continue
                # Otherwise flee away from Baneling AND spread away from other Hydras!
                def esc_bane(q):
                    bd = min(math.dist(q, foes[e]["position"]) for e in close_banes)
                    # Spread penalty if too close to another friendly Hydra/Ling during Baneling threat
                    crowd = sum(
                        max(0.0, 2.9 - math.dist(q, live[b]["position"]))
                        for b in live
                        if b != k and live[b]["unit_type_id"] != BANE
                    )
                    wall = min(q[0], 32.0 - q[0], q[1], 32.0 - q[1])
                    return bd - 0.55 * crowd + 0.20 * min(3.0, wall)
                opts = [(esc_bane(q), mv) for mv, q in _endpoints(s, k)]
                if opts and max(opts)[0] > esc_bane(pos) + 0.08:
                    out[i] = max(opts)[1]
                    continue

            # --- HYDRALISK COOLDOWN KITING vs APPROACHING ZERGLINGS ---
            if self.kite and not self.suppress_ling_kite and uid == HYDRA and cd > 4.0:
                close_lings = [
                    e for e, v in foes.items()
                    if v["unit_type_id"] == LING and rel[e]["distance"] <= 3.6
                ]
                if close_lings:
                    def kite_sc(q):
                        ld = min(math.dist(q, foes[e]["position"]) for e in close_lings)
                        wall = min(q[0], 32.0 - q[0], q[1], 32.0 - q[1])
                        return ld + 0.25 * min(3.0, wall) - 0.06 * math.dist(q, centroid)
                    opts = [(kite_sc(q), mv) for mv, q in _endpoints(s, k)]
                    if opts and max(opts)[0] > kite_sc(pos) + 0.10:
                        out[i] = max(opts)[1]
                        continue

            # Post-option tactic: prioritize an actually legal damaged/approaching bane.
            # This gate is disabled in legacy parity and is shared by both libraries.
            if self.prioritize_damaged_bane and legal and uid != BANE:
                candidates = [e for e in legal if foes[e]["unit_type_id"] == BANE]
                if candidates:
                    tgt = min(candidates, key=lambda e: (foes[e]["health"], rel[e]["distance"], e))
                    out[i] = 6 + int(tgt[1:])
                    if cd <= 8.0:
                        reserved_dmg[tgt] += 12.0 if uid == HYDRA else 5.0
                    continue

            # --- EXPLICIT FOCUS-FIRE WHEN LEGAL ---
            if legal:
                dmg_val = 12.0 if uid == HYDRA else 5.0
                def pick_legal(e):
                    v = foes[e]
                    rem = v["health"] - reserved_dmg[e]
                    overkill = 1 if rem <= 0.1 else 0
                    can_kill = 0 if (0.1 < rem <= dmg_val + 0.1) else 1
                    bane_snipe = 0 if (uid == HYDRA and v["unit_type_id"] == BANE) else 1
                    bane_avoid = 1 if (uid == LING and v["unit_type_id"] == BANE) else 0
                    g_rank = ranked_foes.index(e)
                    return (overkill, bane_avoid, bane_snipe, can_kill, g_rank, rem, rel[e]["distance"])
                tgt = min(legal, key=pick_legal)
                out[i] = 6 + int(tgt[1:])
                if cd <= 8.0:
                    reserved_dmg[tgt] += dmg_val
                continue

            # --- NATIVE RANGE ANNULUS STOP-FIRE FOR READY HYDRALISKS (5.0 < dist <= 6.25) ---
            if uid == HYDRA and in_reach and cd <= 4.0:
                out[i] = 1
                continue

            # --- APPROACH PRIMARY TARGET (step into explicit command range <= 5.0 for coordinated focus-fire!) ---
            # For Zerglings, avoid approaching enemy Baneling unless it's the only enemy
            non_bane = [e for e in ranked_foes if foes[e]["unit_type_id"] != BANE]
            tgt = (non_bane[0] if (uid == LING and non_bane) else ranked_foes[0])
            out[i] = _towards(s, k, foes[tgt]["position"])

        return out, "z_combat"


_ENTRY_DEFAULTS = dict(require_visible_enemy_bane=True, min_bane_dist_le=3.8,
    compact_dist_le=None, spread_dist_le=None, min_visible_banes=1,
    min_ally_clump_le=None, max_ready_hydras_le=None, enemy_bane_min_hp_gt=None,
    allowed_cells=['compact|has_baneling', 'spread|has_baneling'], reenter_cooldown_beats=0)
_TERMINATION_DEFAULTS = dict(exit_if_no_visible_bane=True, exit_bane_dist_gt=5.2,
                           max_window_beats=12, allow_policy_handover=False)
_POST_DEFAULTS = dict(duration_beats=0, prioritize_damaged_bane=False, suppress_ling_kite=False,
                     apply_fm_during_option=False, apply_fm_post_handover=True)


def _number(value, name, low=0., high=100., integer=False, optional=False):
    if value is None and optional:
        return
    if (type(value) not in ((int,) if integer else (int, float))
            or not math.isfinite(value) or not low <= value <= high):
        raise ValueError(f'invalid schedule {name}')


def validate_schedule(obj):
    """Strict declarative JSON schema; return a detached, default-filled value."""
    if not isinstance(obj, dict):
        raise ValueError('schedule must be a JSON object')
    allowed = {'version', 'name', 'description', 'target_slot', 'mode', 'entry',
               'scope', 'termination', 'post_handover'}
    if set(obj)-allowed:
        raise ValueError('unknown schedule fields: '+repr(sorted(set(obj)-allowed)))
    if obj.get('version') != 1 or type(obj.get('version')) is not int:
        raise ValueError('schedule version must be integer 1')
    for name in ('name', 'description'):
        if not isinstance(obj.get(name), str) or not obj[name].strip() or len(obj[name]) > 4096:
            raise ValueError('schedule needs bounded nonempty '+name)
    if obj.get('target_slot') != 'bane_response':
        raise ValueError('only bane_response is a declared shared skill slot')
    out = deepcopy(obj)
    out.setdefault('mode', 'conditional')
    if out['mode'] not in ('legacy_parity', 'conditional'):
        raise ValueError('unknown scheduler mode')
    out.setdefault('scope', 'all_live')
    if out['scope'] not in ('all_live', 'threatened_units'):
        raise ValueError('invalid option scope')
    for key, defaults in (('entry', _ENTRY_DEFAULTS), ('termination', _TERMINATION_DEFAULTS),
                          ('post_handover', _POST_DEFAULTS)):
        value = out.get(key, {})
        if not isinstance(value, dict) or set(value)-set(defaults):
            raise ValueError('invalid '+key+' fields')
        out[key] = dict(deepcopy(defaults), **deepcopy(value))
    e, t, p = out['entry'], out['termination'], out['post_handover']
    for group, names in ((e, ('require_visible_enemy_bane',)),
                         (t, ('exit_if_no_visible_bane', 'allow_policy_handover')),
                         (p, ('prioritize_damaged_bane', 'suppress_ling_kite',
                              'apply_fm_during_option', 'apply_fm_post_handover'))):
        for name in names:
            if type(group[name]) is not bool:
                raise ValueError('schedule '+name+' must be boolean')
    for name in ('min_bane_dist_le', 'compact_dist_le', 'spread_dist_le', 'min_ally_clump_le', 'enemy_bane_min_hp_gt'):
        _number(e[name], name, optional=name != 'min_bane_dist_le')
    for name in ('min_visible_banes', 'max_ready_hydras_le'):
        _number(e[name], name, high=5, integer=True, optional=name == 'max_ready_hydras_le')
    _number(e['reenter_cooldown_beats'], 'reenter_cooldown_beats', high=200, integer=True)
    _number(t['exit_bane_dist_gt'], 'exit_bane_dist_gt')
    _number(t['max_window_beats'], 'max_window_beats', low=1, high=200, integer=True)
    _number(p['duration_beats'], 'duration_beats', high=200, integer=True)
    cells = {'compact|has_baneling', 'spread|has_baneling', 'compact|no_baneling',
             'spread|no_baneling', 'no_baneling'}
    if (not isinstance(e['allowed_cells'], list) or not e['allowed_cells']
            or any(type(x) is not str or x not in cells for x in e['allowed_cells'])
            or len(set(e['allowed_cells'])) != len(e['allowed_cells'])):
        raise ValueError('invalid allowed_cells')
    # P0 is a semantic contract, not a label that can silently hide arbitrary edits.
    if out['mode'] == 'legacy_parity':
        if (e != _ENTRY_DEFAULTS or t != _TERMINATION_DEFAULTS or p != _POST_DEFAULTS
                or out['scope'] != 'threatened_units'):
            raise ValueError('legacy_parity requires the frozen P0 preset; use conditional for edits')
    return out


def p0_schedule():
    return validate_schedule(dict(version=1, name='P0_LEGACY_ZERG',
        description='Frozen BEST_Z_EXPERT with bounded observation-only option windows.',
        target_slot='bane_response', mode='legacy_parity', scope='threatened_units'))


def schedule_hash(obj):
    return hashlib.sha256(json.dumps(validate_schedule(obj), sort_keys=True,
                         separators=(',', ':'), allow_nan=False).encode()).hexdigest()


def _live(s):
    return {k: v for k, v in s['allies'].items() if v['alive']}


def _banes(s):
    return {k: v for k, v in s['visible_enemies'].items()
            if v.get('alive', True) and v['unit_type_id'] == BANE}


def public_opening_cell(s):
    live = _live(s)
    positions = [u['position'] for u in live.values()]
    diameter = max((math.dist(a, b) for a in positions for b in positions), default=0.)
    has_bane = any(u['unit_type_id'] == BANE for u in live.values())
    return ('spread' if diameter > 6. else 'compact')+'|'+('has_baneling' if has_bane else 'no_baneling')


def public_entry_features(s, opening_cell):
    """Current legal public quantities; killable_soon is only a static heuristic."""
    live, banes = _live(s), _banes(s)
    d = min((math.dist(u['position'], v['position']) for u in live.values() for v in banes.values()), default=99.)
    clump = min((math.dist(u['position'], v['position']) for k, u in live.items()
                 for j, v in live.items() if k != j), default=99.)
    ready = {k for k, u in live.items() if u['unit_type_id'] == HYDRA
             and u.get('weapon_cooldown_loops') is not None and u['weapon_cooldown_loops'] <= 4.
             and any(s['relations'][k][e]['smac_attack_available'] for e in banes)}
    killable = any(v['health'] <= 12.0*min(2, sum(
        s['relations'][k][e]['smac_attack_available'] for k in ready)) + .1
        for e, v in banes.items())
    return dict(opening_cell=opening_cell, entry_bane_dist=float(d),
                visible_bane_count=len(banes), ready_hydras_at_entry=len(ready),
                ally_clump_at_entry=float(clump), bane_killable_soon=bool(killable),
                enemy_bane_min_hp=float(min((u['health'] for u in banes.values()), default=99.)),
                live_ally_count=len(live),
                ally_kinds={k: int(u['unit_type_id']) for k, u in live.items()})


def threatened_units(s):
    """Use legacy evasion trigger radii, not unit collision radii."""
    banes = _banes(s)
    return {int(k[1:]) for k, u in _live(s).items() if u['unit_type_id'] in (LING, HYDRA)
            and any(math.dist(u['position'], b['position']) <= (3.8 if u['unit_type_id'] == HYDRA else 3.6)
                    for b in banes.values())}


class ExecutableScheduler:
    """Instance-local option lifecycle, one full handover beat before re-entry."""
    def __init__(self, schedule=None):
        self.schedule = validate_schedule(schedule if schedule is not None else p0_schedule())
        self.opening_cell = None
        self.events = []
        self.active_event = None
        self.last_end = None
        self.post_until = -1
        self.last_step = -1

    @property
    def active(self):
        return self.active_event is not None

    def _entry(self, s, f):
        e = self.schedule['entry']
        permitted = f['opening_cell'] in e['allowed_cells'] or (
            f['opening_cell'].endswith('|no_baneling') and 'no_baneling' in e['allowed_cells'])
        threshold = e['spread_dist_le'] if f['opening_cell'].startswith('spread|') else e['compact_dist_le']
        threshold = e['min_bane_dist_le'] if threshold is None else threshold
        return (permitted and (not e['require_visible_enemy_bane'] or f['visible_bane_count'] > 0)
                and f['visible_bane_count'] >= e['min_visible_banes']
                and f['entry_bane_dist'] <= threshold
                and (e['min_ally_clump_le'] is None or f['ally_clump_at_entry'] <= e['min_ally_clump_le'])
                and (e['max_ready_hydras_le'] is None or f['ready_hydras_at_entry'] <= e['max_ready_hydras_le'])
                and (e['enemy_bane_min_hp_gt'] is None or f['enemy_bane_min_hp'] > e['enemy_bane_min_hp_gt'])
                and (self.schedule['scope'] != 'threatened_units' or bool(threatened_units(s))))

    def terminate(self, step, reason, legal=None, alive=None):
        if not self.active:
            return None
        ev = self.active_event
        ratio = None
        if legal is not None and alive is not None and np.asarray(alive, bool).any():
            ratio = float(np.asarray(legal)[np.asarray(alive, bool), 6:].any(-1).mean())
        ev.update(end_step=int(step), exit_step=int(step), reason=reason, exit_reason=reason,
                  duration_beats=int(step-ev['entry_step']), handover_attackable_ratio=ratio,
                  handover_attackable_fraction=ratio, elimination_confirmed=False,
                  visibility_lost=(reason == 'bane_eliminated'))
        self.active_event = None
        self.last_end = step
        self.post_until = step+self.schedule['post_handover']['duration_beats']
        return ev

    def advance(self, step, state, combat_eligible=True, legal=None):
        if type(step) is not int or step != self.last_step+1:
            raise ValueError('scheduler requires consecutive zero-based decisions; recreate per episode')
        self.last_step = step
        if self.opening_cell is None:
            self.opening_cell = public_opening_cell(state)
        f = public_entry_features(state, self.opening_cell)
        alive = np.array([state['allies'].get(f'u{i}', {}).get('alive', False) for i in range(5)], bool)
        t = self.schedule['termination']
        ended = False
        if self.active:
            reason = None
            if not alive.any():
                reason = 'episode_end'
            elif t['exit_if_no_visible_bane'] and f['visible_bane_count'] == 0:
                reason = 'bane_eliminated'
            elif f['visible_bane_count'] > 0 and f['entry_bane_dist'] > t['exit_bane_dist_gt']:
                reason = 'bane_exited'
            elif step-self.active_event['entry_step'] >= t['max_window_beats']:
                reason = 'timeout'
            if reason is not None:
                self.terminate(step, reason, legal, alive)
                ended = True
        # Post-handover frames have priority over any immediate re-entry rule.
        cooled = self.last_end is None or step > self.last_end+self.schedule['entry']['reenter_cooldown_beats']
        if (not self.active and not ended and combat_eligible and alive.any()
                and step >= self.post_until and cooled and self._entry(state, f)):
            ev = dict(window_id=len(self.events), entry_step=step, enter_step=step,
                      end_step=None, exit_step=None, reason=None, exit_reason=None,
                      entry_features=f, entry_public_sha256=None, entry_prefix_sha256=None,
                      duration_beats=None, handover_attackable_ratio=None,
                      handover_attackable_fraction=None, elimination_confirmed=False)
            self.events.append(ev)
            self.active_event = ev
        scope = set(np.flatnonzero(alive)) if self.schedule['scope'] == 'all_live' else threatened_units(state)
        mask = np.array([i in scope for i in range(5)], bool) & alive & self.active
        return dict(active=self.active, control_scope=mask,
                    window_id=self.active_event['window_id'] if self.active else -1,
                    option_step=step-self.active_event['entry_step'] if self.active else -1,
                    post_handover=step < self.post_until, entry_features=f)


class ZergSkillLibrary:
    """Immutable legacy engine plus instance-local, replaceable bane_response slot."""
    def __init__(self, library='K0', policy=None, schedule=None):
        if library not in ('K0', 'K1'):
            raise ValueError('library must be K0 or K1')
        if library == 'K1' and policy is None:
            raise ValueError('K1 requires a frozen NumPy skill policy')
        self.library, self.policy = library, policy
        self.schedule = validate_schedule(schedule if schedule is not None else p0_schedule())
        self.expert = ZergPolicy(BEST_Z_EXPERT.partition(':')[2])
        self.expert.base_pol = _GatedCleanBase()
        self.tracker, self.base = self.expert.tracker, self.expert.base_pol

    def prepare(self, state):
        self.tracker.update(state)
        # Public muster release is computed exactly by the original rule. Preview
        # is an isolated instance copy, never a second mutation of live memory.
        preview = deepcopy(self.base)
        _, phase = preview.act(state, self.tracker)
        return phase

    def proposal(self, state, decision):
        legacy = self.schedule['mode'] == 'legacy_parity'
        units = set(range(5)) if legacy else set(np.flatnonzero(decision['control_scope']))
        if self.library == 'K1' and decision['active']:
            units -= set(np.flatnonzero(decision['control_scope']))
        self.base.bane_units = units
        p = self.schedule['post_handover']
        self.base.suppress_ling_kite = decision['post_handover'] and p['suppress_ling_kite']
        self.base.prioritize_damaged_bane = decision['post_handover'] and p['prioritize_damaged_bane']
        actions, phase = self.base.act(state, self.tracker)
        # K0/P0 is exact original behavior even when a diagnostic window expires.
        fm = phase != 'z_muster'
        if not (legacy and self.library == 'K0'):
            if decision['active']:
                fm &= p['apply_fm_during_option']
            elif decision['post_handover']:
                fm &= p['apply_fm_post_handover']
        return np.asarray(actions, np.int64), phase, bool(fm)

    def apply_fm(self, state, actions):
        acts, gain = self.expert._apply_fm(state, list(map(int, actions)))
        return np.asarray(acts, np.int64), float(gain)


def _frame_hash(frame):
    fields = ('allies', 'enemies', 'summary', 'global', 'legal', 'alive', 'enemy_mask',
              'prev_exec_action', 'self_geometry', 'ally_edges', 'enemy_edges')
    public = {key: np.asarray(frame[key]).tolist() for key in fields}
    return hashlib.sha256(json.dumps(public, sort_keys=True, separators=(',', ':'), allow_nan=False).encode()).hexdigest()


class OptionTeam:
    """Full public recurrent warm-up; only the declared window owns actions.

    Unused expert orders are retained ONLY in audit base_action. Both network
    history channels are committed as the actual executed command, so no expert
    label enters even a legacy use_base_history=True checkpoint.
    """
    def __init__(self, policy=None, library='K0', schedule=None, sample_seed=0,
                 greedy=True, latent_z=0, window_bc=False):
        if type(sample_seed) is not int or sample_seed < 0:
            raise ValueError('sample_seed must be nonnegative integer')
        self.policy, self.library, self.greedy = policy, library, bool(greedy)
        self.window_bc = bool(window_bc)
        if window_bc and library != 'K0':
            raise ValueError('window BC needs pure K0 expert execution')
        if policy is not None and policy.metadata['config'].get('race', 'protoss') != 'zerg':
            raise ValueError('bane_response requires a Zerg Schema-3 checkpoint')
        self.num_latents = int(getattr(policy, 'num_latents', 0))
        if self.num_latents and (type(latent_z) is not int or not 0 <= latent_z < self.num_latents):
            raise ValueError('latent_z outside model range')
        self.latent_z = latent_z if self.num_latents else -1
        self.schedule = validate_schedule(schedule if schedule is not None else p0_schedule())
        if library == 'K1' and not greedy and (
                self.schedule['post_handover']['apply_fm_during_option'] or
                self.schedule['termination']['allow_policy_handover']):
            raise ValueError('on-policy option training forbids FM override and policy-controlled termination')
        self.skill_library = ZergSkillLibrary(library, policy, self.schedule)
        self.scheduler = ExecutableScheduler(self.schedule)
        self.builder = FeatureBuilder()
        self.hidden, self.critic_hidden = None, None
        self.records, self.telemetry = [], {}
        self.rng = np.random.default_rng(sample_seed)
        self.finished = False
        self.mode, self.race = 'option_window', 'zerg'
        self.combat_start_step = None
        self.decision_entry = None

    @property
    def opening_cell(self):
        return self.scheduler.opening_cell

    @property
    def window_events(self):
        return self.scheduler.events

    def act(self, payload, base_actions=None):
        if self.finished:
            raise RuntimeError('episode finished; create a fresh OptionTeam')
        state = payload['state']
        step = len(self.records)
        legal = legal_mask(state)
        phase = self.skill_library.prepare(state)
        decision = self.scheduler.advance(step, state, phase == 'z_combat', legal)
        # Build before selecting a rule label; only a legal placeholder enters
        # pending history, which is replaced with actual commands before commit.
        feat = self.builder.build(payload, legal.argmax(-1).astype(np.int64))
        feat['latent_z'] = np.int64(self.latent_z)
        output = None
        if self.policy is not None:
            batch = {key: np.asarray(value)[None] for key, value in feat.items() if key != 'base_action'}
            output = self.policy.step(batch, self.hidden, critic_hidden=self.critic_hidden)
            values = np.asarray(output['values'])
            terminal_logits = np.asarray(output['termination_logits'])
            if (values.shape != (1,) or not np.isfinite(values).all()
                    or terminal_logits.shape != (1,) or not np.isfinite(terminal_logits).all()):
                raise ValueError('expected finite team-scalar value and termination logit [B=1]')
            self.hidden, self.critic_hidden = output['final_hidden'], output['final_critic_hidden']
            if (self.library == 'K1' and decision['active'] and decision['option_step'] > 0
                    and self.schedule['termination']['allow_policy_handover']
                    and float(terminal_logits[0]) > 0.):
                self.scheduler.terminate(step, 'policy_handover', legal, feat['alive'])
                decision.update(active=False, control_scope=np.zeros(5, bool), window_id=-1,
                                option_step=-1, post_handover=step < self.scheduler.post_until)
        if self.scheduler.active and self.scheduler.active_event['entry_step'] == step:
            event = self.scheduler.active_event
            event['entry_public_sha256'] = _frame_hash(feat)
            prefix = np.asarray([r['actions'] for r in self.records], dtype='<i8').reshape(-1, 5)
            event['entry_prefix_sha256'] = hashlib.sha256(prefix.tobytes()).hexdigest()
            if self.combat_start_step is None:
                self.combat_start_step = step
                self.decision_entry = dict(event['entry_features'])
        base, phase, fm = self.skill_library.proposal(state, decision)
        control = (decision['control_scope'].copy() if self.library == 'K1' else np.zeros(5, bool))
        actions = base.copy()
        probability = np.eye(11, dtype=np.float64)[base]
        old_value = 0. if output is None else float(np.asarray(output['values']).reshape(-1)[0])
        if output is not None:
            proposed = masked_probabilities(output['logits'][0], legal)
            for i in np.flatnonzero(control):
                actions[i] = int(proposed[i].argmax()) if self.greedy else int(self.rng.choice(11, p=proposed[i]))
            probability[control] = proposed[control]
        gain = 0.
        if fm:
            actions, gain = self.skill_library.apply_fm(state, actions)
            if control.any():
                # This is evaluation-only deterministic search, never on-policy.
                probability = np.eye(11, dtype=np.float64)[actions]
            else:
                base = actions.copy()
                probability = np.eye(11, dtype=np.float64)[base]
        if (not np.take_along_axis(legal, actions[:, None], -1).all()
                or np.any(actions[~feat['alive']] != 0)):
            raise ValueError('option shell produced illegal final primitive action')
        if not np.array_equal(actions[~control], base[~control]):
            if not (fm and self.greedy):
                raise AssertionError('uncontrolled units must execute the rule proposal')
        logp = float(np.log(probability[np.flatnonzero(control), actions[control]]).sum()) if control.any() else 0.
        pending_obs, _ = self.builder._pending
        self.builder._pending = (pending_obs, actions.copy())
        self.builder.commit(actions)
        row = {key: np.array(value, copy=True) for key, value in feat.items()}
        row.update(actions=actions.copy(), base_action=base.copy(), control_mask=control,
            effective_legal=legal.copy(), behavior_probabilities=probability,
            old_log_prob=np.float64(logp), old_values=np.float64(old_value), rewards=np.float32(0.),
            terminated=np.bool_(False), truncated=np.bool_(False), termination_action=np.int64(0),
            termination_mask=np.bool_(False), g_phase=np.asarray(phase),
            combat_started=np.bool_(phase == 'z_combat'), option_active=np.bool_(decision['active']),
            option_window_id=np.int64(decision['window_id']), option_step=np.int64(decision['option_step']),
            window_mask=decision['control_scope'].copy(), fm_applied=np.bool_(fm))
        self.records.append(row)
        self.telemetry = dict(phase=phase, option_active=decision['active'], option_step=decision['option_step'],
                              fm_applied=fm, fm_gain=gain, library=self.library,
                              base_action=base.tolist(), exec_action=actions.tolist())
        return actions.tolist()

    def finish(self, payload, won):
        if self.finished or not self.records:
            raise RuntimeError('finish requires a nonempty unfinished episode')
        self.finished = True
        self.records[-1]['terminated'] = np.bool_(True)
        self.records[-1]['rewards'] = np.float32(bool(won))
        self.scheduler.terminate(len(self.records), 'episode_end')
        placeholder = legal_mask(payload['state']).argmax(-1).astype(np.int64)
        return self.builder.build(payload, placeholder)
