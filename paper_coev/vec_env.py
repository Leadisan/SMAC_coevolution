"""Persistent warm-reset SMACv2 vectorized environment, strict OOD manifests, public metrics, and stats."""
from __future__ import annotations

from copy import deepcopy
import ctypes
import hashlib
import json
import math
import os
from pathlib import Path
import pickle
import signal
import struct
import subprocess
import sys
from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple

import numpy as np

from .config import (
    RACE_META,
    SMAC_MAP_DIR,
    UNIT_ATTRIBUTES,
    build_official_smacv2_kwargs,
    configure_runtime,
)


def _set_pdeathsig() -> None:
    """Ensure child worker (and its SC2 subprocess) gets SIGTERM if parent dies."""
    try:
        libc = ctypes.CDLL("libc.so.6")
        PR_SET_PDEATHSIG = 1
        libc.prctl(PR_SET_PDEATHSIG, signal.SIGTERM)
    except Exception:
        pass


def wilson_ci(wins: int, n: int, z: float = 1.959963984540054) -> Tuple[float, float]:
    """Exact Wilson score 95% confidence interval for a binomial proportion."""
    if n <= 0:
        return (0.0, 0.0)
    p = wins / n
    denom = 1.0 + (z * z) / n
    center = (p + (z * z) / (2.0 * n)) / denom
    half = (z / denom) * math.sqrt((p * (1.0 - p) + (z * z) / (4.0 * n)) / n)
    return (max(0.0, center - half), min(1.0, center + half))


def exact_mcnemar(outcomes_a: Sequence[int], outcomes_b: Sequence[int]) -> Dict[str, Any]:
    """Exact two-sided binomial McNemar test comparing B vs A on paired binary outcomes.

    Returns wins_a, wins_b, saved (B=1,A=0), lost (B=0,A=1), net (saved-lost), p_value.
    """
    assert len(outcomes_a) == len(outcomes_b), "Paired outcomes must have equal length"
    n = len(outcomes_a)
    saved = 0
    lost = 0
    wins_a = 0
    wins_b = 0
    for a, b in zip(outcomes_a, outcomes_b):
        ia, ib = int(bool(a)), int(bool(b))
        wins_a += ia
        wins_b += ib
        if ib == 1 and ia == 0:
            saved += 1
        elif ib == 0 and ia == 1:
            lost += 1
    discordant = saved + lost
    if discordant == 0:
        p_val = 1.0
    else:
        k = min(saved, lost)
        # Exact two-sided binomial tail at p=0.5 using math.comb
        tail = sum(math.comb(discordant, i) for i in range(0, k + 1)) / (2.0 ** discordant)
        p_val = min(1.0, 2.0 * tail)
    return dict(
        n=n,
        wins_a=wins_a,
        wins_b=wins_b,
        rate_a=wins_a / max(1, n),
        rate_b=wins_b / max(1, n),
        saved=saved,
        lost=lost,
        net=saved - lost,
        p_value=float(p_val),
    )


class SMACv2EpisodeFactory:
    """Deterministic, zero-leak generator of official SMACv2 reset_config specs."""

    def __init__(self, race: str = "protoss", regime: str = "in_dist", n_units: int = 5, seed: int = 0):
        self.race = race
        self.regime = regime
        self.n_units = int(n_units)
        self.seed = int(seed)
        self.meta = RACE_META[race]
        self.rng = np.random.default_rng(self.seed)
        self.unit_types = np.array(self.meta["unit_types"])
        self.rare_unit = self.meta["rare_unit"]
        self.exceptions = set(self.meta["exception_unit_types"])

        # Weights and spawn distribution probability matching official SMACv2 distributions.py
        if regime in ("rare_heavy_curriculum", "pure_with_rare"):
            self.weights = np.array([0.35, 0.35, 0.30], dtype=np.float64)
        elif regime == "ood_roster":
            self.weights = np.array([0.30, 0.30, 0.40], dtype=np.float64)
        elif regime == "melee_heavy_curriculum":
            # Boost melee type (zealot=1 for protoss, zergling=0 for zerg, marauder=1 for terran)
            if race == "protoss":
                self.weights = np.array([0.25, 0.65, 0.10], dtype=np.float64)
            elif race == "zerg":
                self.weights = np.array([0.65, 0.25, 0.10], dtype=np.float64)
            else:
                self.weights = np.array([0.25, 0.65, 0.10], dtype=np.float64)
        else:
            self.weights = np.array(self.meta["weights"], dtype=np.float64)

        self.map_x = 32.0
        self.map_y = 32.0

    def _sample_team(self) -> List[str]:
        for _ in range(1000):
            team = list(self.rng.choice(self.unit_types, size=(self.n_units,), p=self.weights))
            if self.exceptions and all(m in self.exceptions for m in team):
                continue
            rare_cnt = sum(1 for m in team if m == self.rare_unit)
            if self.regime == "train_ood_roster" and rare_cnt >= 2:
                continue
            if self.regime == "ood_roster" and rare_cnt < 2:
                continue
            if self.regime == "pure_with_rare" and rare_cnt < 1:
                continue
            perm = self.rng.permutation(len(team))
            return [str(team[i]) for i in perm]
        raise RuntimeError(f"Failed to sample valid team for regime={self.regime}")

    def _sample_reflect_positions(self) -> Tuple[np.ndarray, np.ndarray]:
        ally = np.column_stack([
            self.rng.uniform(0.0, self.map_x / 2.0 - 1.0, size=(self.n_units,)),
            self.rng.uniform(0.0, self.map_y, size=(self.n_units,)),
        ])
        enemy = np.zeros_like(ally)
        enemy[:, 0] = self.map_x - ally[:, 0]
        enemy[:, 1] = ally[:, 1]
        return ally, enemy

    def _sample_surrounded_positions(self) -> Tuple[np.ndarray, np.ndarray]:
        offset = 2.0
        centre = np.array([self.map_x / 2.0, self.map_y / 2.0], dtype=np.float64)
        diag_center = {
            0: np.array([self.map_x / 2.0 - offset, self.map_y / 2.0 - offset]),
            1: np.array([self.map_x / 2.0 - offset, self.map_y / 2.0 + offset]),
            2: np.array([self.map_x / 2.0 + offset, self.map_y / 2.0 + offset]),
            3: np.array([self.map_x / 2.0 + offset, self.map_y / 2.0 - offset]),
        }
        diag_corner = {
            0: np.array([0.0, 0.0]),
            1: np.array([0.0, self.map_y]),
            2: np.array([self.map_x, self.map_y]),
            3: np.array([self.map_x, 0.0]),
        }
        ally = np.tile(centre, (self.n_units, 1))
        enemy = np.zeros((self.n_units, 2), dtype=np.float64)
        n_groups = int(self.rng.integers(1, 5))
        group_membership = self.rng.multinomial(self.n_units, np.ones(n_groups) / n_groups)
        group_pos = self.rng.uniform(size=(n_groups,))
        group_diags = self.rng.choice(np.arange(4), size=(n_groups,), replace=False)
        idx = 0
        for g in range(n_groups):
            cnt = int(group_membership[g])
            if cnt <= 0:
                continue
            t = float(group_pos[g])
            d = int(group_diags[g])
            enemy[idx : idx + cnt, :] = diag_center[d] * t + diag_corner[d] * (1.0 - t)
            idx += cnt
        return ally, enemy

    def next_spec(self) -> Dict[str, Any]:
        team = self._sample_team()
        if self.regime in ("train_reflect", "pure_reflect"):
            spawn_kind = "reflect"
        elif self.regime in ("ood_spawn_surrounded", "pure_surrounded"):
            spawn_kind = "surrounded"
        elif self.regime == "spread_curriculum":
            spawn_kind = "reflect" if self.rng.random() <= 0.85 else "surrounded"
        elif self.regime == "surrounded_curriculum":
            spawn_kind = "surrounded" if self.rng.random() <= 0.85 else "reflect"
        else:
            spawn_kind = "reflect" if self.rng.random() <= 0.50 else "surrounded"

        if spawn_kind == "reflect":
            ally_pos, enemy_pos = self._sample_reflect_positions()
        else:
            ally_pos, enemy_pos = self._sample_surrounded_positions()

        rare_cnt = sum(1 for u in team if u == self.rare_unit)
        return dict(
            ally_team=team,
            enemy_team=list(team),
            ally_start_positions=ally_pos.tolist(),
            enemy_start_positions=enemy_pos.tolist(),
            meta=dict(
                race=self.race,
                regime=self.regime,
                spawn_kind=spawn_kind,
                rare_count=rare_cnt,
            ),
        )


def spec_to_reset_config(spec: Dict[str, Any]) -> Dict[str, Any]:
    """Convert serializable episode spec into StarCraft2Env.reset(reset_config) dict."""
    return {
        "team_gen": {
            "ally_team": list(spec["ally_team"]),
            "enemy_team": list(spec["enemy_team"]),
            "id": 0,
        },
        "ally_start_positions": {
            "item": np.asarray(spec["ally_start_positions"], dtype=np.float64),
            "id": 0,
        },
        "enemy_start_positions": {
            "item": np.asarray(spec["enemy_start_positions"], dtype=np.float64),
            "id": 0,
        },
    }


def generate_frozen_panel(
    path: Path,
    race: str,
    regime: str,
    n_episodes: int,
    seed: int,
    n_units: int = 5,
    overwrite: bool = False,
    study: Optional[str] = None,
    suite: Optional[str] = None,
) -> Dict[str, Any]:
    """Create (or load existing) frozen paired evaluation panel JSON compatible with baselines & paper_coev."""
    from .protocol import digest as proto_digest

    path = Path(path)
    if path.exists() and not overwrite:
        return load_frozen_panel(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    resolved_study = study or ("generalization" if regime in ("ood_spawn_surrounded", "ood_roster", "train_reflect", "train_ood_roster") else "main")
    resolved_suite = suite or regime
    factory = SMACv2EpisodeFactory(race=race, regime=regime, n_units=n_units, seed=seed)
    cases = []
    for ep_idx in range(n_episodes):
        sp = factory.next_spec()
        ep_seed = int(seed) + ep_idx
        reset_config = {
            "team_gen": {
                "ally_team": list(sp["ally_team"]),
                "enemy_team": list(sp["enemy_team"]),
                "id": 0,
            },
            "ally_start_positions": {
                "item": sp["ally_start_positions"],
                "id": 0,
            },
            "enemy_start_positions": {
                "item": sp["enemy_start_positions"],
                "id": 0,
            },
        }
        identity = {
            "race": race,
            "study": resolved_study,
            "suite": resolved_suite,
            "seed": ep_seed,
            "geometry": sp["meta"]["spawn_kind"],
            "reset_config": reset_config,
        }
        case_id = proto_digest(identity)
        cases.append({**identity, "case_id": case_id, "ep_idx": ep_idx})
    payload = dict(
        schema="paired-smacv2-panels-v1",
        race=race,
        regime=regime,
        study=resolved_study,
        suite=resolved_suite,
        n_units=int(n_units),
        n_episodes=int(n_episodes),
        seed=int(seed),
        cases=cases,
        sha256=proto_digest(cases),
    )
    path.write_text(json.dumps(payload, indent=2, sort_keys=True), encoding="utf-8")
    return payload


def load_frozen_panel(path: Path) -> Dict[str, Any]:
    return json.loads(Path(path).read_text(encoding="utf-8"))


# ---------------------------------------------------------------------------
# Strictly Public Observation Parser (ZERO access to env.get_state()!)
# ---------------------------------------------------------------------------

def get_obs_layout(race: str, n_units: int = 5) -> Dict[str, int]:
    """Exact verified SMACv2 official obs layout (obs_own_pos=True, conic_fov=False)."""
    has_shield = 1 if race == "protoss" else 0
    n_types = 3
    move_dim = 4
    # enemy: shootable(1), dist(1), rel_x(1), rel_y(1), health(1), [shield(1)], type(3)
    enemy_feat = 5 + has_shield + n_types
    # ally: visible(1), dist(1), rel_x(1), rel_y(1), health(1), [shield(1)], type(3)
    ally_feat = 5 + has_shield + n_types
    # own: health(1), [shield(1)], pos_x(1), pos_y(1), type(3)
    own_feat = 3 + has_shield + n_types
    enemy_start = move_dim
    ally_start = enemy_start + n_units * enemy_feat
    own_start = ally_start + (n_units - 1) * ally_feat
    total = own_start + own_feat
    return dict(
        has_shield=has_shield,
        n_types=n_types,
        n_units=n_units,
        move_dim=move_dim,
        enemy_feat=enemy_feat,
        ally_feat=ally_feat,
        own_feat=own_feat,
        enemy_start=enemy_start,
        ally_start=ally_start,
        own_start=own_start,
        total=total,
    )


def extract_public_step_info(
    obs: np.ndarray,
    avail: np.ndarray,
    race: str,
    actions: Optional[np.ndarray] = None,
    prev_vitality: Optional[np.ndarray] = None,
    prev_alive: Optional[np.ndarray] = None,
) -> Dict[str, Any]:
    """Compute strictly legal public-observation tactical features for planning, rewards, & BDs.

    NEVER touches env.get_state() or hidden enemies.
    """
    obs = np.asarray(obs, dtype=np.float32)
    avail = np.asarray(avail, dtype=np.float32)
    n_agents = obs.shape[0]
    lay = get_obs_layout(race, n_agents)
    has_sh = lay["has_shield"]
    own_s = lay["own_start"]
    en_s = lay["enemy_start"]
    ef = lay["enemy_feat"]
    meta = RACE_META[race]
    unit_names = meta["unit_types"]
    attrs = UNIT_ATTRIBUTES[race]
    melee_ids = {i for i, u in enumerate(unit_names) if attrs[u]["melee"] == 1}
    ranged_ids = {i for i, u in enumerate(unit_names) if attrs[u]["ranged"] == 1}
    rare_id = meta["rare_idx"]

    # Alive flag: in SMACv2, dead agents have avail[0] == 1 and sum(avail[1:]) == 0, AND own_health == 0
    own_hp = obs[:, own_s]
    own_sh = obs[:, own_s + 1] if has_sh else np.zeros(n_agents, dtype=np.float32)
    pos_idx = own_s + 1 + has_sh
    pos_xy = obs[:, pos_idx : pos_idx + 2] * 32.0
    type_bits = obs[:, pos_idx + 2 : pos_idx + 2 + lay["n_types"]]
    type_ids = np.argmax(type_bits, axis=1)
    type_valid = np.sum(type_bits, axis=1) > 0.5
    alive = (own_hp > 1e-6) | (avail[:, 0] < 0.5)
    # Double check: if avail[:,0]==1 and no other actions available, unit is dead
    alive = alive & (np.sum(avail[:, 1:], axis=1) > 0.5)

    n_alive = int(np.sum(alive))
    vitality = (0.5 * (own_hp + own_sh) if has_sh else own_hp.copy()) * alive.astype(np.float32)
    team_hp_frac = float(np.sum(vitality) / max(1, n_agents))

    # Counts of alive unit archetypes (strictly from each alive agent's own public type_bits)
    rare_alive = int(sum(1 for i in range(n_agents) if alive[i] and type_valid[i] and int(type_ids[i]) == rare_id))
    melee_alive = int(sum(1 for i in range(n_agents) if alive[i] and type_valid[i] and int(type_ids[i]) in melee_ids))
    ranged_alive = int(sum(1 for i in range(n_agents) if alive[i] and type_valid[i] and int(type_ids[i]) in ranged_ids))

    # Pairwise distance among alive allies
    alive_pos = pos_xy[alive]
    if len(alive_pos) >= 2:
        diffs = alive_pos[:, None, :] - alive_pos[None, :, :]
        dmat = np.sqrt(np.sum(diffs * diffs, axis=-1))
        tri = dmat[np.triu_indices(len(alive_pos), k=1)]
        ally_spread = float(np.mean(tri))
        max_ally_spread = float(np.max(tri))
    else:
        ally_spread = 0.0
        max_ally_spread = 0.0

    # Visible enemies aggregated strictly across alive allies' local obs (no hidden enemies!)
    enemies = obs[:, en_s : en_s + n_agents * ef].reshape(n_agents, n_agents, ef)
    # An enemy slot e is visible to agent i if dist > 0 or health > 0 or shootable > 0
    en_visible = (
        (enemies[:, :, 0] > 0.5)
        | (enemies[:, :, 1] > 1e-6)
        | (enemies[:, :, 4] > 1e-6)
    ) & alive[:, None]
    any_enemy_vis = np.any(en_visible, axis=0)  # (n_enemies,)
    visible_enemy_count = int(np.sum(any_enemy_vis))

    if np.any(en_visible):
        vis_dists = enemies[:, :, 1][en_visible]
        min_enemy_dist = float(np.min(vis_dists))
        mean_enemy_dist = float(np.mean(vis_dists))
        # Mean visible enemy HP (deduplicated per enemy slot)
        en_hps = []
        for e in range(n_agents):
            vis_i = np.where(en_visible[:, e])[0]
            if len(vis_i) > 0:
                eh = float(np.mean(enemies[vis_i, e, 4]))
                if has_sh:
                    eh = 0.5 * (eh + float(np.mean(enemies[vis_i, e, 5])))
                en_hps.append(eh)
        visible_enemy_hp_mean = float(np.mean(en_hps)) if en_hps else 0.0
    else:
        min_enemy_dist = 1.0
        mean_enemy_dist = 1.0
        visible_enemy_hp_mean = 0.0

    # Shootable flags from avail_actions[:, 6:]
    can_shoot = (np.sum(avail[:, 6:], axis=1) > 0.5) & alive
    shootable_ally_frac = float(np.sum(can_shoot) / max(1, n_alive))
    any_shootable = bool(np.any(can_shoot))
    in_contact = bool(visible_enemy_count > 0 and (any_shootable or min_enemy_dist < 0.85))

    # Action-derived behavioral metrics
    attack_frac = 0.0
    move_frac = 0.0
    kite_frac = 0.0
    focus_concentration = 0.0
    wasted_move_when_shootable = 0.0
    if actions is not None and n_alive > 0:
        acts = np.asarray(actions, dtype=np.int64)
        alive_acts = acts[alive]
        is_atk = alive_acts >= 6
        is_mov = (alive_acts >= 2) & (alive_acts <= 5)
        attack_frac = float(np.mean(is_atk))
        move_frac = float(np.mean(is_mov))
        # Kite/reposition fraction: alive ranged units moving when enemies are visible
        if visible_enemy_count > 0 and ranged_alive > 0:
            ranged_moving = sum(
                1 for i in range(n_agents)
                if alive[i] and type_valid[i] and int(type_ids[i]) in ranged_ids and 2 <= int(acts[i]) <= 5
            )
            kite_frac = float(ranged_moving / max(1, ranged_alive))
        # Focus concentration: among attacking units, max share targeting same enemy
        atk_targets = alive_acts[is_atk] - 6
        if len(atk_targets) > 0:
            _, counts = np.unique(atk_targets, return_counts=True)
            focus_concentration = float(np.max(counts) / len(atk_targets))
        # Wasted move while shootable
        if np.any(can_shoot):
            shoot_acts = acts[can_shoot]
            wasted_move_when_shootable = float(np.mean(shoot_acts < 6))

    # Step-to-step damage & multi-ally drop (splash/focus trauma indicator)
    multi_ally_drop = 0.0
    ally_damage_taken = 0.0
    ally_deaths_step = 0
    if prev_vitality is not None and prev_alive is not None:
        drops = np.maximum(0.0, prev_vitality - vitality) * prev_alive.astype(np.float32)
        ally_damage_taken = float(np.sum(drops))
        multi_ally_drop = 1.0 if int(np.sum(drops >= 0.12)) >= 2 else 0.0
        ally_deaths_step = int(np.sum(prev_alive & (~alive)))

    return dict(
        alive_count=n_alive,
        team_hp_frac=team_hp_frac,
        ally_spread=ally_spread,
        max_ally_spread=max_ally_spread,
        rare_alive=rare_alive,
        melee_alive=melee_alive,
        ranged_alive=ranged_alive,
        visible_enemy_count=visible_enemy_count,
        min_enemy_dist=min_enemy_dist,
        mean_enemy_dist=mean_enemy_dist,
        visible_enemy_hp_mean=visible_enemy_hp_mean,
        shootable_ally_frac=shootable_ally_frac,
        any_shootable=1.0 if any_shootable else 0.0,
        in_contact=1.0 if in_contact else 0.0,
        attack_frac=attack_frac,
        move_frac=move_frac,
        kite_frac=kite_frac,
        focus_concentration=focus_concentration,
        wasted_move_when_shootable=wasted_move_when_shootable,
        multi_ally_drop=multi_ally_drop,
        ally_damage_taken=ally_damage_taken,
        ally_deaths_step=ally_deaths_step,
        # Internal arrays for state continuity (stripped before JSON / sandbox)
        _vitality=vitality,
        _alive=alive,
    )


def public_sandbox_view(info: Dict[str, Any]) -> Dict[str, float]:
    """Return strictly numeric public step dict safe for AST reward sandbox."""
    return {k: float(v) for k, v in info.items() if not k.startswith("_") and isinstance(v, (int, float, bool))}


def classify_opening_regime(step0_info: Dict[str, Any]) -> Dict[str, Any]:
    """Classify opening battle regime STRICTLY from beat-0 public observations."""
    max_sp = float(step0_info["max_ally_spread"])
    rare_cnt = int(step0_info["rare_alive"])
    melee_cnt = int(step0_info["melee_alive"])
    spawn_layout = "compact" if max_sp <= 5.0 else "spread"
    rare_flag = "with_rare" if rare_cnt >= 1 else "no_rare"
    rare_bucket = "rare0" if rare_cnt == 0 else ("rare1" if rare_cnt == 1 else "rare2p")
    melee_bucket = "melee_heavy" if melee_cnt >= 3 else ("ranged_only" if melee_cnt == 0 else "balanced")
    return dict(
        spawn_layout=spawn_layout,
        rare_flag=rare_flag,
        rare_bucket=rare_bucket,
        melee_bucket=melee_bucket,
        regime_4=f"{spawn_layout}_{rare_flag}",
        max_ally_spread=round(max_sp, 3),
        rare_count=rare_cnt,
        melee_count=melee_cnt,
    )


class EpisodeTracker:
    """Accumulates pure trajectory Behavioral Descriptors (BDs) and diagnostics per episode."""

    def __init__(self, race: str):
        self.race = race
        self.reset()

    def reset(self) -> None:
        self.steps = 0
        self.contact_steps = 0
        self.opening_regime: Optional[Dict[str, Any]] = None
        self.prev_vitality: Optional[np.ndarray] = None
        self.prev_alive: Optional[np.ndarray] = None
        self.sum_spread = 0.0
        self.sum_focus = 0.0
        self.focus_steps = 0
        self.sum_move = 0.0
        self.sum_kite = 0.0
        self.sum_contact_dist = 0.0
        self.sum_wasted_move = 0.0
        self.multi_drop_steps = 0
        self.first_death_step: Optional[int] = None
        self.last_hp_frac = 1.0
        self.last_alive = 5

    def on_reset(self, obs: np.ndarray, avail: np.ndarray) -> Dict[str, Any]:
        self.reset()
        info = extract_public_step_info(obs, avail, self.race)
        self.opening_regime = classify_opening_regime(info)
        self.prev_vitality = info["_vitality"]
        self.prev_alive = info["_alive"]
        self.last_hp_frac = float(info["team_hp_frac"])
        self.last_alive = int(info["alive_count"])
        return info

    def on_step(self, obs_next: np.ndarray, avail_next: np.ndarray, actions: np.ndarray) -> Dict[str, Any]:
        info = extract_public_step_info(
            obs_next,
            avail_next,
            self.race,
            actions=actions,
            prev_vitality=self.prev_vitality,
            prev_alive=self.prev_alive,
        )
        self.steps += 1
        self.prev_vitality = info["_vitality"]
        self.prev_alive = info["_alive"]
        self.last_hp_frac = float(info["team_hp_frac"])
        self.last_alive = int(info["alive_count"])
        self.sum_move += float(info["move_frac"])
        self.sum_kite += float(info["kite_frac"])
        self.sum_wasted_move += float(info["wasted_move_when_shootable"])
        if info["multi_ally_drop"] > 0.5:
            self.multi_drop_steps += 1
        if info["ally_deaths_step"] > 0 and self.first_death_step is None:
            self.first_death_step = self.steps
        if info["in_contact"] > 0.5:
            self.contact_steps += 1
            self.sum_spread += float(info["ally_spread"])
            self.sum_contact_dist += float(info["mean_enemy_dist"])
        if info["focus_concentration"] > 0.0:
            self.focus_steps += 1
            self.sum_focus += float(info["focus_concentration"])
        return info

    def summarize(self, won: bool, ep_return: float) -> Dict[str, Any]:
        t = max(1, self.steps)
        ct = max(1, self.contact_steps)
        # Pure trajectory Behavioral Descriptor (3 normalized axes in [0, 1])
        engage_spread = min(1.0, (self.sum_spread / ct) / 14.0) if self.contact_steps > 0 else 0.0
        focus_conc = (self.sum_focus / self.focus_steps) if self.focus_steps > 0 else 0.0
        move_ratio = self.sum_move / t
        kite_ratio = self.sum_kite / t
        engage_dist = (self.sum_contact_dist / ct) if self.contact_steps > 0 else 1.0
        return dict(
            won=int(bool(won)),
            ep_return=float(ep_return),
            ep_len=int(self.steps),
            opening_regime=self.opening_regime or {},
            regime_4=(self.opening_regime or {}).get("regime_4", "unknown"),
            bd=dict(
                engage_spread=round(float(engage_spread), 4),
                focus_conc=round(float(focus_conc), 4),
                move_ratio=round(float(move_ratio), 4),
                kite_ratio=round(float(kite_ratio), 4),
                engage_dist=round(float(engage_dist), 4),
            ),
            diag=dict(
                contact_steps=int(self.contact_steps),
                multi_drop_steps=int(self.multi_drop_steps),
                first_death_step=int(self.first_death_step) if self.first_death_step is not None else int(self.steps),
                wasted_move_rate=round(float(self.sum_wasted_move / t), 4),
                final_alive=int(self.last_alive),
                final_hp_frac=round(float(self.last_hp_frac), 4),
            ),
        )


# ---------------------------------------------------------------------------
# Subprocess Persistent Warm-Reset SMACv2 Workers
# ---------------------------------------------------------------------------

def _smac_worker(conn, worker_id: int, race: str, regime: str, n_units: int, seed: int) -> None:
    """Dedicated persistent SC2 worker process (1 SC2 binary, warm-resets for 15-20x speedup)."""
    _set_pdeathsig()
    configure_runtime()
    from smacv2.env.starcraft2.maps import smac_maps
    from smacv2.env.starcraft2.starcraft2 import CannotResetException, StarCraft2Env

    smac_maps.SMACMap.directory = str(SMAC_MAP_DIR)
    env_kwargs = build_official_smacv2_kwargs(race=race, regime=regime, n_units=n_units, seed=seed)
    env = StarCraft2Env(**env_kwargs)
    factory = SMACv2EpisodeFactory(race=race, regime=regime, n_units=n_units, seed=seed + 10007 * (worker_id + 1))

    def _do_reset(spec: Optional[Dict[str, Any]] = None) -> Tuple[np.ndarray, np.ndarray, np.ndarray, Dict[str, Any]]:
        for attempt in range(8):
            cur_spec = spec if (spec is not None and attempt == 0) else factory.next_spec()
            rcfg = spec_to_reset_config(cur_spec)
            try:
                env.reset(rcfg)
                obs = np.asarray(env.get_obs(), dtype=np.float32)
                state = np.asarray(env.get_state(), dtype=np.float32)
                avail = np.asarray(env.get_avail_actions(), dtype=np.float32)
                return obs, state, avail, cur_spec.get("meta", {})
            except CannotResetException:
                continue
        raise RuntimeError(f"Worker {worker_id} failed to reset SC2 after 8 attempts")

    try:
        while True:
            cmd, payload = conn.recv()
            if cmd == "env_info":
                conn.send(env.get_env_info())
            elif cmd == "set_regime":
                new_regime, new_seed = payload
                factory = SMACv2EpisodeFactory(race=race, regime=new_regime, n_units=n_units, seed=int(new_seed))
                conn.send(True)
            elif cmd == "reset":
                obs, state, avail, meta = _do_reset(payload)
                conn.send((obs, state, avail, meta))
            elif cmd == "step":
                actions = payload
                reward, terminated, info = env.step(actions)
                if terminated:
                    win = bool(info.get("battle_won", False))
                    # Read terminal obs/avail before reset for episode diagnostics
                    obs_term = np.asarray(env.get_obs(), dtype=np.float32)
                    avail_term = np.asarray(env.get_avail_actions(), dtype=np.float32)
                    conn.send((obs_term, None, avail_term, float(reward), True, {"battle_won": win, **info}))
                else:
                    obs = np.asarray(env.get_obs(), dtype=np.float32)
                    state = np.asarray(env.get_state(), dtype=np.float32)
                    avail = np.asarray(env.get_avail_actions(), dtype=np.float32)
                    conn.send((obs, state, avail, float(reward), False, info))
            elif cmd == "step_auto":
                actions = payload
                reward, terminated, info = env.step(actions)
                if terminated:
                    obs_term = np.asarray(env.get_obs(), dtype=np.float32)
                    avail_term = np.asarray(env.get_avail_actions(), dtype=np.float32)
                    win = bool(info.get("battle_won", False))
                    next_obs, next_state, next_avail, next_meta = _do_reset(None)
                    conn.send((
                        next_obs,
                        next_state,
                        next_avail,
                        float(reward),
                        True,
                        {
                            "battle_won": win,
                            "obs_term": obs_term,
                            "avail_term": avail_term,
                            "next_meta": next_meta,
                        },
                    ))
                else:
                    obs = np.asarray(env.get_obs(), dtype=np.float32)
                    state = np.asarray(env.get_state(), dtype=np.float32)
                    avail = np.asarray(env.get_avail_actions(), dtype=np.float32)
                    conn.send((obs, state, avail, float(reward), False, {}))
            elif cmd == "close":
                break
            else:
                raise ValueError(f"Unknown worker cmd: {cmd}")
    finally:
        try:
            env.close()
        except Exception:
            pass
        try:
            conn.close()
        except Exception:
            pass


class _FdPipeConn:
    """Binary length-prefixed pickle IPC channel over dedicated OS pipe FDs."""

    def __init__(self, r_fd: int, w_fd: int):
        self.r_fd = r_fd
        self.w_fd = w_fd
        self._closed = False

    def send(self, obj: Any) -> None:
        data = pickle.dumps(obj, protocol=pickle.HIGHEST_PROTOCOL)
        hdr = struct.pack("!I", len(data))
        mv = memoryview(hdr + data)
        written = 0
        while written < len(mv):
            written += os.write(self.w_fd, mv[written:])

    def recv(self) -> Any:
        hdr = self._read_exact(4)
        (size,) = struct.unpack("!I", hdr)
        data = self._read_exact(size)
        return pickle.loads(data)

    def _read_exact(self, n: int) -> bytes:
        chunks = []
        rem = n
        while rem > 0:
            b = os.read(self.r_fd, rem)
            if not b:
                raise EOFError("Worker pipe closed unexpectedly")
            chunks.append(b)
            rem -= len(b)
        return b"".join(chunks)

    def close(self) -> None:
        if self._closed:
            return
        self._closed = True
        for fd in (self.r_fd, self.w_fd):
            try:
                os.close(fd)
            except Exception:
                pass


CONDA_PYTHON = Path("/home/ubuntu/yunpan/RSI-STAR/.conda/bin/python")


class SubprocSMACVecEnv:
    """Vectorized persistent warm-reset SMACv2 environment pool backed by fast .conda workers."""

    def __init__(self, n_envs: int, race: str = "protoss", regime: str = "in_dist", n_units: int = 5, base_seed: int = 1000):
        self.n_envs = int(n_envs)
        self.race = race
        self.regime = regime
        self.n_units = int(n_units)
        self.base_seed = int(base_seed)
        self.parents: List[_FdPipeConn] = []
        self.procs: List[subprocess.Popen] = []

        worker_env = os.environ.copy()
        worker_env["PYTHONDONTWRITEBYTECODE"] = "1"
        worker_env["TMPDIR"] = "/home/ubuntu/yunpan/RSI-STAR/paper_coev/.tmp"
        worker_env["SC2PATH"] = "/home/ubuntu/yunpan/RSI-STAR/StarCraftII"
        worker_env["PYTHONPATH"] = "/home/ubuntu/yunpan/RSI-STAR/baselines/repos/smacv2:/home/ubuntu/yunpan/RSI-STAR"
        worker_env.pop("PROTOCOL_BUFFERS_PYTHON_IMPLEMENTATION", None)
        for k in ("http_proxy", "https_proxy", "HTTP_PROXY", "HTTPS_PROXY", "all_proxy", "ALL_PROXY"):
            worker_env.pop(k, None)

        import importlib.util
        if importlib.util.find_spec("pysc2") is not None:
            py_exe = sys.executable
        else:
            py_exe = str(CONDA_PYTHON) if CONDA_PYTHON.exists() else sys.executable
        for i in range(self.n_envs):
            p2c_r, p2c_w = os.pipe()
            c2p_r, c2p_w = os.pipe()
            cmd = [
                py_exe,
                "-u",
                "-m",
                "paper_coev.sc2_worker_proc",
                str(p2c_r),
                str(c2p_w),
                str(i),
                str(race),
                str(regime),
                str(n_units),
                str(base_seed + i),
            ]
            proc = subprocess.Popen(
                cmd,
                stdin=subprocess.DEVNULL,
                stdout=subprocess.DEVNULL,
                stderr=subprocess.DEVNULL,
                pass_fds=(p2c_r, c2p_w),
                preexec_fn=_set_pdeathsig,
                env=worker_env,
            )
            os.close(p2c_r)
            os.close(c2p_w)
            self.parents.append(_FdPipeConn(c2p_r, p2c_w))
            self.procs.append(proc)

        self.parents[0].send(("env_info", None))
        self.env_info = self.parents[0].recv()
        self.n_agents = int(self.env_info["n_agents"])
        self.n_actions = int(self.env_info["n_actions"])
        self.obs_shape = int(self.env_info["obs_shape"])
        self.state_shape = int(self.env_info["state_shape"])
        self.episode_limit = int(self.env_info["episode_limit"])
        self._closed = False

    def set_regime(self, regime: str, seed: int) -> None:
        self.regime = regime
        for i, conn in enumerate(self.parents):
            conn.send(("set_regime", (regime, int(seed) + 10007 * (i + 1))))
        for conn in self.parents:
            conn.recv()

    def reset_all(self, specs: Optional[List[Optional[Dict[str, Any]]]] = None) -> Tuple[np.ndarray, np.ndarray, np.ndarray, List[Dict[str, Any]]]:
        for i, conn in enumerate(self.parents):
            sp = specs[i] if specs is not None else None
            conn.send(("reset", sp))
        obs_l, state_l, avail_l, meta_l = [], [], [], []
        for conn in self.parents:
            o, s, a, m = conn.recv()
            obs_l.append(o)
            state_l.append(s)
            avail_l.append(a)
            meta_l.append(m)
        return np.stack(obs_l, axis=0), np.stack(state_l, axis=0), np.stack(avail_l, axis=0), meta_l

    def step_auto(self, actions: np.ndarray) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, List[Dict[str, Any]]]:
        """Step all envs with automatic warm-reset on termination."""
        for i, conn in enumerate(self.parents):
            conn.send(("step_auto", [int(x) for x in actions[i]]))
        obs_l, state_l, avail_l, rew_l, done_l, info_l = [], [], [], [], [], []
        for conn in self.parents:
            o, s, a, r, d, info = conn.recv()
            obs_l.append(o)
            state_l.append(s)
            avail_l.append(a)
            rew_l.append(r)
            done_l.append(d)
            info_l.append(info)
        return (
            np.stack(obs_l, axis=0),
            np.stack(state_l, axis=0),
            np.stack(avail_l, axis=0),
            np.asarray(rew_l, dtype=np.float32),
            np.asarray(done_l, dtype=bool),
            info_l,
        )

    def evaluate_panel(
        self,
        panel: Dict[str, Any],
        policy_runner: Any,
        deterministic: bool = True,
        strict_restart: bool = True,
    ) -> Dict[str, Any]:
        """Evaluate any policy/hierarchical runner on a frozen paired panel with 100% exact ordering.

        `policy_runner` must implement:
          - reset_envs(env_indices, obs_batch, avail_batch)
          - act(obs_batch, avail_batch, env_indices, deterministic=True) -> actions (len, n_agents)
        """
        from .protocol import case_to_spec, digest, validate_panel
        if "cases" in panel:
            validate_panel(panel)
        episodes = [case_to_spec(c) for c in panel.get("cases", panel.get("episodes", []))]
        if strict_restart:
            for conn in self.parents:
                conn.send(("eval_mode", None))
            for conn in self.parents:
                conn.recv()
        initial_hashes = [None] * self.n_envs
        total_eps = len(episodes)
        results: List[Optional[Dict[str, Any]]] = [None] * total_eps

        next_ep = 0
        active_ep: List[Optional[int]] = [None] * self.n_envs
        trackers = [EpisodeTracker(self.race) for _ in range(self.n_envs)]
        ep_returns = [0.0] * self.n_envs

        obs_cur = np.zeros((self.n_envs, self.n_agents, self.obs_shape), dtype=np.float32)
        avail_cur = np.zeros((self.n_envs, self.n_agents, self.n_actions), dtype=np.float32)

        # Dispatch initial batch
        init_indices = []
        for w in range(self.n_envs):
            if next_ep < total_eps:
                active_ep[w] = next_ep
                self.parents[w].send(("eval_reset", (episodes[next_ep], strict_restart)))
                next_ep += 1
                init_indices.append(w)
        for w in init_indices:
            o, _, a, meta = self.parents[w].recv()
            initial_hashes[w] = meta["initial_state_hash"]
            obs_cur[w] = o
            avail_cur[w] = a
            ep_returns[w] = 0.0
            trackers[w].on_reset(o, a)
        if init_indices:
            policy_runner.reset_envs(init_indices, obs_cur[init_indices], avail_cur[init_indices])

        finished = 0
        while finished < total_eps:
            live_w = [w for w in range(self.n_envs) if active_ep[w] is not None]
            acts = policy_runner.act(
                obs_cur[live_w],
                avail_cur[live_w],
                env_indices=live_w,
                deterministic=deterministic,
            )
            for idx_in_batch, w in enumerate(live_w):
                self.parents[w].send(("step", [int(x) for x in acts[idx_in_batch]]))

            to_reset = []
            for idx_in_batch, w in enumerate(live_w):
                o_next, _, a_next, rew, done, info = self.parents[w].recv()
                ep_returns[w] += float(rew)
                trackers[w].on_step(o_next, a_next, acts[idx_in_batch])
                if done:
                    ep_id = active_ep[w]
                    assert ep_id is not None
                    summary = trackers[w].summarize(bool(info.get("battle_won", False)), ep_returns[w])
                    summary.update(case_id=episodes[ep_id].get("case_id", digest(episodes[ep_id])),
                                   seed=episodes[ep_id].get("seed", panel.get("seed")),
                                   initial_state_hash=initial_hashes[w], strict_restart=strict_restart)
                    summary["ep_idx"] = ep_id
                    summary["spec_meta"] = episodes[ep_id].get("meta", {})
                    if hasattr(policy_runner, "get_env_telemetry"):
                        summary["planner_telemetry"] = policy_runner.get_env_telemetry(w)
                    results[ep_id] = summary
                    finished += 1
                    if next_ep < total_eps:
                        active_ep[w] = next_ep
                        self.parents[w].send(("eval_reset", (episodes[next_ep], strict_restart)))
                        next_ep += 1
                        to_reset.append(w)
                    else:
                        active_ep[w] = None
                else:
                    obs_cur[w] = o_next
                    avail_cur[w] = a_next

            if to_reset:
                for w in to_reset:
                    o, _, a, meta = self.parents[w].recv()
                    initial_hashes[w] = meta["initial_state_hash"]
                    obs_cur[w] = o
                    avail_cur[w] = a
                    ep_returns[w] = 0.0
                    trackers[w].on_reset(o, a)
                policy_runner.reset_envs(to_reset, obs_cur[to_reset], avail_cur[to_reset])

        ep_list = [r for r in results if r is not None]
        return aggregate_eval_results(ep_list, panel)

    def close(self) -> None:
        if self._closed:
            return
        self._closed = True
        for conn in self.parents:
            try:
                conn.send(("close", None))
            except Exception:
                pass
        for proc in self.procs:
            try:
                proc.wait(timeout=5.0)
            except Exception:
                try:
                    proc.terminate()
                    proc.wait(timeout=2.0)
                except Exception:
                    try:
                        proc.kill()
                    except Exception:
                        pass
        for conn in self.parents:
            try:
                conn.close()
            except Exception:
                pass


def aggregate_eval_results(episodes: List[Dict[str, Any]], panel: Dict[str, Any]) -> Dict[str, Any]:
    """Aggregate per-episode evaluation records into overall, per-regime, and BD summaries."""
    n = len(episodes)
    wins = sum(int(e["won"]) for e in episodes)
    ci_lo, ci_hi = wilson_ci(wins, n)
    outcomes = [int(e["won"]) for e in episodes]

    by_regime: Dict[str, Dict[str, Any]] = {}
    by_rare: Dict[str, Dict[str, Any]] = {}
    by_melee: Dict[str, Dict[str, Any]] = {}

    def _accum(bucket_map: Dict[str, Dict[str, Any]], key: str, ep: Dict[str, Any]) -> None:
        b = bucket_map.setdefault(key, dict(n=0, wins=0, sum_ret=0.0, sum_len=0.0, multi_drop=0.0, wasted=0.0))
        b["n"] += 1
        b["wins"] += int(ep["won"])
        b["sum_ret"] += float(ep["ep_return"])
        b["sum_len"] += float(ep["ep_len"])
        b["multi_drop"] += float(ep["diag"].get("multi_drop_steps", 0))
        b["wasted"] += float(ep["diag"].get("wasted_move_rate", 0.0))

    for ep in episodes:
        op = ep.get("opening_regime", {})
        _accum(by_regime, ep.get("regime_4", "unknown"), ep)
        _accum(by_rare, op.get("rare_bucket", "unknown"), ep)
        _accum(by_melee, op.get("melee_bucket", "unknown"), ep)

    def _finalize(bucket_map: Dict[str, Dict[str, Any]]) -> Dict[str, Dict[str, Any]]:
        out = {}
        for k, b in sorted(bucket_map.items()):
            lo, hi = wilson_ci(b["wins"], b["n"])
            out[k] = dict(
                n=b["n"],
                wins=b["wins"],
                win_rate=round(b["wins"] / max(1, b["n"]), 4),
                ci95=[round(lo, 4), round(hi, 4)],
                mean_return=round(b["sum_ret"] / max(1, b["n"]), 3),
                mean_len=round(b["sum_len"] / max(1, b["n"]), 2),
                mean_multi_drop=round(b["multi_drop"] / max(1, b["n"]), 3),
                mean_wasted_move=round(b["wasted"] / max(1, b["n"]), 4),
            )
        return out

    bd_keys = ("engage_spread", "focus_conc", "move_ratio", "kite_ratio", "engage_dist")
    bd_mean = {
        k: round(float(np.mean([e["bd"][k] for e in episodes])), 4) if episodes else 0.0
        for k in bd_keys
    }

    return dict(
        panel_regime=panel.get("regime", "unknown"),
        panel_sha256=panel.get("sha256", ""),
        n=n,
        wins=wins,
        win_rate=round(wins / max(1, n), 4),
        ci95=[round(ci_lo, 4), round(ci_hi, 4)],
        mean_return=round(float(np.mean([e["ep_return"] for e in episodes])), 3) if episodes else 0.0,
        mean_len=round(float(np.mean([e["ep_len"] for e in episodes])), 2) if episodes else 0.0,
        bd_mean=bd_mean,
        by_regime=_finalize(by_regime),
        by_rare=_finalize(by_rare),
        by_melee=_finalize(by_melee),
        outcomes=outcomes,
        episodes=episodes,
    )
