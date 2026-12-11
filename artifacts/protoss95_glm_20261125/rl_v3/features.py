"""One public observation encoder for protoss_5_vs_5 trace rows and live payloads.

At decision t call build(public_observation, current_G_orders), then commit the
orders actually issued. Outcomes in the next build describe the observed t→t+1
transition. Calling reset also clears any pending decision. Unit IDs index rows
or attack columns only. No actor feature encodes a slot number or the current G
label. The archived public format has stable per-episode unit IDs but no SC2 tags.
"""
from dataclasses import dataclass
from math import dist, hypot

import numpy as np


UNIT_COUNT, ACTION_COUNT = 5, 11
MAP_SIZE, EPISODE_LIMIT, MOVE_SCALE, COOLDOWN_SCALE = 32., 200, 2., 32.
# Type index, max HP, max shield, native weapon range, collision radius.
STATS = {73: (0, 100., 50., .1, .5), 74: (1, 80., 80., 6., .625),
         4: (2, 200., 150., 7., 1.)}
RACE_STATS = {'protoss': STATS, 'zerg': {105:(0,35.,0.,.10009765625,.375), 107:(1,90.,0.,5.,.625), 9:(2,30.,0.,.25,.375)}}
SHARED_FIELDS = ("zealot", "stalker", "colossus", "x", "y", "hp", "shield")
ALLY_FIELDS = SHARED_FIELDS + ("cooldown", "cooldown_known")
ENEMY_FIELDS = SHARED_FIELDS + ("also_seen_last_beat", "dx", "dy", "hp_delta", "shield_delta")
OUTCOME_FIELDS = ("had_previous_decision", "hp_delta", "shield_delta", "dx", "dy",
                  "cooldown_pair_known", "cooldown_reset_observed", "died")
ACTION_CLASSES = ("noop", "stop", "north", "south", "east", "west", "attack")
SUMMARY_FIELDS = (OUTCOME_FIELDS + tuple("prev_base_" + k for k in ACTION_CLASSES)
                  + tuple("prev_exec_" + k for k in ACTION_CLASSES)
                  + ("attackable_fraction", "enemies_in_range_of_me", "enemies_i_can_reach"))
GLOBAL_FIELDS = ("elapsed", "alive_fraction", "visible_fraction", "team_hp", "team_shield",
                 "center_x", "center_y", "diameter", "allies_with_attack")
ALLY_DIM, ENEMY_DIM = len(ALLY_FIELDS), len(ENEMY_FIELDS)
SUMMARY_DIM, GLOBAL_DIM, OUTCOME_DIM = len(SUMMARY_FIELDS), len(GLOBAL_FIELDS), len(OUTCOME_FIELDS)
SELF_GEOMETRY_FIELDS = ('north_boundary', 'south_boundary', 'east_boundary', 'west_boundary',
                        'north_legal', 'south_legal', 'east_legal', 'west_legal',
                        'ready_4', 'ready_8', 'cooldown_32', 'centroid_dx', 'centroid_dy')
ALLY_EDGE_FIELDS = ('dx_16', 'dy_16', 'distance_16', 'collision_margin_4', 'same_type')
ENEMY_EDGE_FIELDS = ('dx_16', 'dy_16', 'distance_16', 'own_range_margin_8',
                     'enemy_range_margin_8', 'legal_attack', 'hold_range_band', 'approach_cosine')
SELF_GEOMETRY_DIM, ALLY_EDGE_DIM, ENEMY_EDGE_DIM = 13, 5, 8


def geometry_features(frame, race='protoss'):
    """Derive schema-3 geometry from public encoded entities, for one frame or [...,5,*].

    The same function upgrades existing cached shards and encodes live frames.
    Edges point FROM the row ally TO the column entity. Boundary distances use
    /32, relative displacements and centroid offsets /16. Enemy motion is the
    last observed displacement, never an enemy command or hidden cooldown.
    """
    allies = np.asarray(frame['allies'], np.float32)
    enemies = np.asarray(frame['enemies'], np.float32)
    alive, seen = np.asarray(frame['alive'], bool), np.asarray(frame['enemy_mask'], bool)
    # Sanitize before arithmetic, including NaNs in masked slots.
    own = np.where(alive[..., None], allies, 0.)
    foe = np.where(seen[..., None], enemies, 0.)
    pos, epos = own[..., 3:5] * 32., foe[..., 3:5] * 32.
    kinds, ekinds = own[..., :3].argmax(-1), foe[..., :3].argmax(-1)
    radii = np.asarray([.375,.625,.375] if race=='zerg' else [.5, .625, 1.], np.float32)
    ranges = np.asarray([.10009765625,5.,.25] if race=='zerg' else [.1, 6., 7.], np.float32)
    limits = np.asarray([2.,5.,2.] if race=='zerg' else [2., 6., 7.], np.float32)
    r, er = radii[kinds], radii[ekinds]
    geometry = np.zeros((*alive.shape, SELF_GEOMETRY_DIM), np.float32)
    x, y = own[..., 3], own[..., 4]
    geometry[..., :4] = np.stack((1.-y, y, 1.-x, x), axis=-1)
    geometry[..., 4:8] = np.asarray(frame['legal'])[..., 2:6]
    cd, known = own[..., 7] * COOLDOWN_SCALE, own[..., 8] > .5
    geometry[..., 8] = known & (cd <= 4.)
    geometry[..., 9] = known & (cd <= 8.)
    geometry[..., 10] = np.where(known, own[..., 7], 0.)
    # Stored public centroid gives exact offline/live parity for old shards too.
    center = np.asarray(frame['global'], np.float32)[..., 5:7] * 32.
    geometry[..., 11:13] = (center[..., None, :] - pos) / 16.
    geometry = np.where(alive[..., None], geometry, 0.)

    delta = pos[..., None, :, :] - pos[..., :, None, :]
    distance = np.sqrt(np.square(delta).sum(-1))
    ally_edges = np.concatenate((delta / 16., (distance / 16.)[..., None],
                     ((distance-r[..., :, None]-r[..., None, :])/4.)[..., None],
                     (kinds[..., :, None] == kinds[..., None, :])[..., None]), axis=-1)
    ally_edges = np.where((alive[..., :, None] & alive[..., None, :])[..., None], ally_edges, 0.)
    delta = epos[..., None, :, :] - pos[..., :, None, :]
    distance = np.sqrt(np.square(delta).sum(-1))
    collision = r[..., :, None] + er[..., None, :]
    own_reach = ranges[kinds][..., :, None] + collision
    enemy_reach = ranges[ekinds][..., None, :] + collision
    movement = foe[..., 8:10] * MOVE_SCALE
    toward = -delta + movement[..., None, :, :]
    denom = np.linalg.norm(movement, axis=-1)[..., None, :] * np.linalg.norm(toward, axis=-1)
    cosine = (movement[..., None, :, :] * toward).sum(-1) / np.maximum(denom, np.float32(1e-12))
    cosine = np.where((foe[..., 7] > .5)[..., None, :] & (denom > 1e-12), np.clip(cosine, -1., 1.), 0.)
    band = (distance >= limits[kinds][..., :, None]) & (distance <= own_reach)
    enemy_edges = np.concatenate((delta / 16., (distance / 16.)[..., None],
                     ((distance-own_reach)/8.)[..., None], ((distance-enemy_reach)/8.)[..., None],
                     np.asarray(frame['legal'])[..., 6:, None], band[..., None], cosine[..., None]), axis=-1)
    enemy_edges = np.where((alive[..., :, None] & seen[..., None, :])[..., None], enemy_edges, 0.)
    if race=='zerg':
        is_bane = (ekinds==2) & seen
        blast_margin = (distance-2.2-r[..., :, None])/8.
        hydra_ring = (kinds[..., :, None]==1) & (distance>5.) & (distance<=6.25)
        extra = np.stack((np.broadcast_to(is_bane[..., None, :],distance.shape), blast_margin, hydra_ring),-1)
        extra = np.where((alive[..., :,None]&seen[..., None,:])[...,None],extra,0.)
        enemy_edges = np.concatenate((enemy_edges,extra),-1)
        nearest = np.where(is_bane[..., None,:],blast_margin,1.).min(-1)
        own_extra = np.stack((kinds==2,nearest,(hydra_ring&seen[...,None,:]).any(-1)),-1)
        geometry = np.concatenate((geometry,np.where(alive[...,None],own_extra,0.)),-1)
    elif race!='protoss':
        raise ValueError('unsupported geometry race')
    return dict(self_geometry=geometry.astype(np.float32), ally_edges=ally_edges.astype(np.float32),
                enemy_edges=enemy_edges.astype(np.float32))


@dataclass(frozen=True)
class Unit:
    kind: int
    x: float
    y: float
    hp: float
    shield: float
    cooldown: float | None
    tag: str | None


@dataclass
class Observation:
    beat: int
    episode: object
    allies: tuple
    enemies: tuple
    legal: np.ndarray


def _read_unit(raw, trace, own, stats=STATS):
    if raw is None:
        return None
    if trace:
        kind, pos, hp, shield = raw[:4]
        cooldown = raw[4] if own else None
        tag = None
    else:
        if not raw["alive"]:
            return None
        kind, pos = raw["unit_type_id"], raw["position"]
        hp, shield = raw["health"], raw["shield"]
        cooldown = raw.get("weapon_cooldown_loops") if own else None
        tag = str(raw["tag"]) if raw.get("tag") is not None else None
    if int(kind) not in stats:
        raise ValueError(f"unexpected unit type {kind}")
    return Unit(int(kind), float(pos[0]), float(pos[1]), float(hp), float(shield),
                None if cooldown is None else float(cooldown), tag)


def normalize_public(source, stats=STATS):
    """Read a bridge state, live payload, collector record, or archived public trace row."""
    payload = source.get("payload", source)
    state = payload.get("state", payload)
    trace = "masks" in state and "step" in state
    allies = tuple(_read_unit(state["allies"].get(f"u{i}"), trace, True, stats) for i in range(UNIT_COUNT))
    enemies = tuple(_read_unit(state["visible_enemies"].get(f"e{i}"), trace, False, stats) for i in range(UNIT_COUNT))
    if trace:
        legal = np.array(state["masks"], dtype=bool, copy=True)
        beat = int(state["step"]) - 1
    else:
        legal = np.zeros((UNIT_COUNT, ACTION_COUNT), bool)
        for i, unit in enumerate(allies):
            if unit is None:
                legal[i, 0] = True
                continue
            actor = f"u{i}"
            legal[i, 1] = True
            for move in state["movement_candidates"][actor]:
                action = int(move)
                if action not in (2, 3, 4, 5):
                    raise ValueError(f"invalid public movement {action}")
                legal[i, action] = True
            for j, enemy in enumerate(enemies):
                if enemy is not None:
                    legal[i, 6 + j] = state["relations"][actor][f"e{j}"]["smac_attack_available"]
        beat = EPISODE_LIMIT - int(state["steps_remaining"])
    if legal.shape != (UNIT_COUNT, ACTION_COUNT):
        raise ValueError(f"invalid public action mask shape {legal.shape}")
    alive = np.asarray([unit is not None for unit in allies])
    visible = np.asarray([unit is not None for unit in enemies])
    if (np.any(legal[:, 0] != ~alive) or legal[~alive, 1:].any() or not legal[alive, 1].all()
            or legal[:, 6:][:, ~visible].any()):
        raise ValueError("public legal mask disagrees with unit liveness or visibility")
    return Observation(beat, state.get("episode"), allies, enemies, legal)


def _same_unit(previous, current):
    return (previous is not None and current is not None and previous.kind == current.kind
            and previous.tag == current.tag)


def _shared(unit, row, stats=STATS):
    kind, max_hp, max_shield, _, _ = stats[unit.kind]
    row[kind] = 1.
    row[3:7] = unit.x / MAP_SIZE, unit.y / MAP_SIZE, unit.hp / max_hp, unit.shield / max(1.,max_shield)


def _difference(previous, current, stats=STATS):
    _, max_hp, max_shield, _, _ = stats[previous.kind]
    return ((current.hp - previous.hp) / max_hp, (current.shield - previous.shield) / max(1.,max_shield),
            (current.x - previous.x) / MOVE_SCALE, (current.y - previous.y) / MOVE_SCALE)


def _orders(values, legal):
    orders = np.asarray(values)
    if (orders.shape != (UNIT_COUNT,) or not np.issubdtype(orders.dtype, np.integer)
            or np.any(orders < 0) or np.any(orders >= ACTION_COUNT)):
        raise ValueError("orders must be five integer SMAC action IDs")
    if not legal[np.arange(UNIT_COUNT), orders].all():
        raise ValueError(f"illegal orders for this observation: {orders.tolist()}")
    return orders.astype(np.int64, copy=True)


class FeatureBuilder:
    def __init__(self, race='protoss'):
        self.race=race
        self.stats=RACE_STATS[race]
        self.reset()

    def reset(self):
        self._previous = None
        self._previous_base = None
        self._previous_exec = None
        self._pending = None

    def build(self, source, base_action, roles=None, enemy_roles=None, protected_mask=None):
        """Bind public entity slots for this beat. A/B keep their role even when protected."""
        if self._pending is not None:
            raise RuntimeError("commit the issued actions or reset before the next build")
        obs = normalize_public(source, self.stats)
        base = _orders(base_action, obs.legal)
        role_ids = np.zeros(UNIT_COUNT, dtype=np.int64) if roles is None else np.asarray(roles)
        if (role_ids.shape != (UNIT_COUNT,) or not np.issubdtype(role_ids.dtype, np.integer)
                or np.any(role_ids < 0) or np.any(role_ids > 3)):
            raise ValueError("roles must be five integers with 0=none, 1=A, 2=B, 3=protected teammate")
        enemy_ids = np.zeros(UNIT_COUNT, np.int64) if enemy_roles is None else np.asarray(enemy_roles)
        protected = np.zeros(UNIT_COUNT, bool) if protected_mask is None else np.asarray(protected_mask)
        for name, flag in (("enemy_roles", enemy_ids), ("protected_mask", protected)):
            if (flag.shape != (UNIT_COUNT,) or flag.dtype.kind not in "biu"
                    or not np.isin(flag, (0, 1)).all()):
                raise ValueError(f"{name} must be a vector of five binary flags")
        previous = self._previous
        if previous is not None:
            changed_episode = (obs.episode is not None and previous.episode is not None
                               and obs.episode != previous.episode)
            if changed_episode or obs.beat != previous.beat + 1:
                previous = None
        alive = np.asarray([u is not None for u in obs.allies], dtype=bool)
        visible = np.asarray([u is not None for u in obs.enemies], dtype=bool)
        reset = np.ones(UNIT_COUNT, dtype=bool)
        prev_base = np.zeros(UNIT_COUNT, dtype=np.int64)
        prev_exec = np.zeros_like(prev_base)
        allies = np.zeros((UNIT_COUNT, ALLY_DIM), dtype=np.float32)
        enemies = np.zeros((UNIT_COUNT, ENEMY_DIM), dtype=np.float32)
        outcomes = np.zeros((UNIT_COUNT, OUTCOME_DIM), dtype=np.float32)
        summary = np.zeros((UNIT_COUNT, SUMMARY_DIM), dtype=np.float32)
        for j, enemy in enumerate(obs.enemies):
            if enemy is None:
                continue
            _shared(enemy, enemies[j], self.stats)
            old = previous.enemies[j] if previous is not None else None
            if _same_unit(old, enemy):
                dh, ds, dx, dy = _difference(old, enemy, self.stats)
                enemies[j, 7:] = 1., dx, dy, dh, ds

        for i, unit in enumerate(obs.allies):
            old = previous.allies[i] if previous is not None else None
            if unit is None:
                if old is not None:
                    # Audit the last real command, including mortal transitions.
                    # The dead unit's recurrent token remains zero and resets.
                    prev_base[i] = self._previous_base[i]
                    prev_exec[i] = self._previous_exec[i]
                    _, max_hp, max_shield, _, _ = self.stats[old.kind]
                    outcomes[i, :3] = 1., -old.hp / max_hp, -old.shield / max(1.,max_shield)
                    outcomes[i, 7] = 1.
                continue
            _shared(unit, allies[i], self.stats)
            if unit.cooldown is not None:
                allies[i, 7:] = unit.cooldown / COOLDOWN_SCALE, 1.
            if _same_unit(old, unit):
                reset[i] = False
                prev_base[i] = self._previous_base[i]
                prev_exec[i] = self._previous_exec[i]
                outcomes[i, 0] = 1.
                outcomes[i, 1:5] = _difference(old, unit, self.stats)
                if old.cooldown is not None and unit.cooldown is not None:
                    # Native eight-loop decision cadence. A reset is inferred only
                    # when cooldown exceeds its passive decay by half a loop.
                    # This cannot attribute any damage to the unit or its target.
                    passive = max(0., old.cooldown - 8.)
                    outcomes[i, 5:7] = 1., float(unit.cooldown > passive + .5)
                summary[i, :OUTCOME_DIM] = outcomes[i]
                summary[i, OUTCOME_DIM + min(prev_base[i], 6)] = 1.
                summary[i, OUTCOME_DIM + len(ACTION_CLASSES) + min(prev_exec[i], 6)] = 1.
            outgoing = incoming = 0
            own_range, own_radius = self.stats[unit.kind][3:]
            for enemy in obs.enemies:
                if enemy is None:
                    continue
                enemy_range, enemy_radius = self.stats[enemy.kind][3:]
                distance = hypot(unit.x - enemy.x, unit.y - enemy.y)
                reach = own_radius + enemy_radius
                incoming += distance <= enemy_range + reach
                outgoing += distance <= own_range + reach
            summary[i, -3:] = (obs.legal[i, 6:].sum() / UNIT_COUNT, incoming / UNIT_COUNT,
                               outgoing / UNIT_COUNT)

        positions = [(u.x, u.y) for u in obs.allies if u is not None]
        diameter = max((dist(a, b) for i, a in enumerate(positions) for b in positions[i+1:]), default=0.)
        center_x, center_y = np.mean(positions, axis=0) if positions else (0., 0.)
        team = np.asarray((obs.beat / EPISODE_LIMIT, alive.mean(), visible.mean(),
                           allies[:, 5].mean(), allies[:, 6].mean(), center_x / MAP_SIZE,
                           center_y / MAP_SIZE, diameter / MAP_SIZE,
                           obs.legal[:, 6:].any(axis=1).mean()), dtype=np.float32)
        roles_out = role_ids.astype(np.int64, copy=True)
        roles_out[~alive] = 0
        protected = alive & (protected.astype(bool) | (roles_out == 3))
        roles_out[protected & (roles_out == 0)] = 3
        enemy_ids = np.where(visible, enemy_ids, 0).astype(np.int64)
        self._pending = obs, base
        result = {"allies": allies, "enemies": enemies, "summary": summary, "global": team,
                "legal": obs.legal.copy(), "alive": alive, "enemy_mask": visible, "reset": reset,
                "valid": np.bool_(True), "base_action": base.copy(), "roles": roles_out,
                "enemy_roles": enemy_ids, "protected_mask": protected,
                "prev_base_action": prev_base, "prev_exec_action": prev_exec, "outcomes": outcomes}
        result.update(geometry_features(result, self.race))
        return result

    def commit(self, exec_action):
        """Commit the selected final commands, which may differ from the supplied G orders."""
        if self._pending is None:
            raise RuntimeError("build an observation before committing actions")
        obs, base = self._pending
        self._previous_exec = _orders(exec_action, obs.legal)
        self._previous, self._previous_base = obs, base
        self._pending = None
