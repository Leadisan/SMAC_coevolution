"""Executable Functional Skill Contracts, Clean Visibility-Safe Verifiers & Predicates for BiCoSkill V6.

Every single field in a V6 Functional Skill Contract D_r is strictly consumed by the runtime
trigger FSM, role partitioner, reward function, or contract-scoped deployment gate. Zero prose-only
control fields; zero fake enemy damage when enemies vanish from sight.
"""
from __future__ import annotations

from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np
from jsonschema import Draft202012Validator

from paper_coev.coev_options.options import extract_ally_xy_vit
from paper_coev.coev_v5.coordinator_v5 import resolve_roles
from paper_coev.coev_v51.stage2_multirole import per_enemy_visibility_and_vitality
from paper_coev.coev_v5_loop.p2_multirole import _extract_unit_types, _nearest_visible_enemy_per_agent
from paper_coev.networks import get_obs_layout
from paper_coev.vec_env import classify_opening_regime, extract_public_step_info

CELLS = ("compact_balanced", "compact_melee", "spread_balanced", "spread_melee")
SCOPES = (
    "all",
    "spread",
    "compact",
    "balanced",
    "melee",
    "with_rare",
    "no_rare",
    *CELLS,
)
SKILL_CLASSES = (
    "opening_pre",
    "role_specialist",
    "cross_role_parallel",
    "phased_handover",
)
TRIGGER_KINDS = (
    "opening_spread",
    "pressured_ranged",
    "ranged_on_contact",
    "first_contact_window",
    "endgame_low_count",
)
PRIMARY_ROLES = (
    "all_allies",
    "pressured_ranged",
    "all_ranged",
    "all_melee",
)
SUPPORT_MODES = (
    "none",
    "nearest_melee",
    "nearest_ally",
    "all_melee",
)


def opening_cell_from_label(label: Dict[str, Any]) -> str:
    layout = str(label["spawn_layout"])
    melee = int(label["melee_count"])
    return f"{layout}_{'melee' if melee >= 3 else 'balanced'}"


def opening_info_from_obs(obs: np.ndarray, avail: np.ndarray, race: str = "protoss") -> Dict[str, Any]:
    """Public step-0 opening descriptors computed strictly from initial observations."""
    pub = extract_public_step_info(obs, avail, race)
    label = classify_opening_regime(pub)
    c = opening_cell_from_label(label)
    xy, _, alive = extract_ally_xy_vit(obs, race)
    live_xy = xy[alive] if np.any(alive) else xy
    centroid = live_xy.mean(axis=0)
    max_centroid_dist = float(np.linalg.norm(live_xy - centroid, axis=1).max()) if len(live_xy) else 0.0
    return dict(
        cell=c,
        spawn_layout=str(label["spawn_layout"]),
        melee_count=int(label["melee_count"]),
        has_rare=bool(label.get("rare_count", 0) > 0),
        max_ally_spread=float(label.get("max_ally_spread", 0.0)),
        max_centroid_dist=max_centroid_dist,
    )


def opening_matches_scope(opening_info: Dict[str, Any], scope: str) -> bool:
    if scope == "all":
        return True
    layout = str(opening_info["spawn_layout"])
    melee = int(opening_info["melee_count"])
    c = str(opening_info["cell"])
    has_rare = bool(opening_info["has_rare"])
    return scope in (
        layout,
        c,
        "melee" if melee >= 3 else "balanced",
        "with_rare" if has_rare else "no_rare",
    )


def spec_matches_scope(sp: Dict[str, Any], scope: str) -> bool:
    if scope == "all":
        return True
    xy = np.asarray(sp["ally_start_positions"], dtype=float)
    max_pw = float(np.max(np.linalg.norm(xy[:, None] - xy[None, :], axis=-1))) if len(xy) else 0.0
    layout = "spread" if max_pw > 5.0 else "compact"
    team = sp["ally_team"]
    melee = sum(1 for u in team if u == "zealot")
    has_rare = "colossus" in team
    c = f"{layout}_{'melee' if melee >= 3 else 'balanced'}"
    return scope in (
        layout,
        c,
        "melee" if melee >= 3 else "balanced",
        "with_rare" if has_rare else "no_rare",
    )


def functional_contract_schema(allowed_classes: Optional[Sequence[str]] = None) -> Dict[str, Any]:
    """Strict JSON Schema for an executable V6 Functional Skill Contract D_r."""
    cls_enum = list(allowed_classes) if allowed_classes is not None else list(SKILL_CLASSES)
    return {
        "type": "object",
        "properties": {
            "skill_name": {"type": "string", "minLength": 3, "maxLength": 48},
            "skill_class": {"type": "string", "enum": cls_enum},
            "target_scope": {"type": "string", "enum": list(SCOPES)},
            "focused_workers": {"type": "integer", "enum": [4, 8, 12]},
            "trigger": {
                "type": "object",
                "properties": {
                    "kind": {"type": "string", "enum": list(TRIGGER_KINDS)},
                    "min_spread": {"type": "number", "minimum": 0.0, "maximum": 30.0},
                    "max_spread": {"type": "number", "minimum": 1.0, "maximum": 40.0},
                    "rally_radius": {"type": "number", "minimum": 2.0, "maximum": 8.0},
                    "hp_thresh": {"type": "number", "minimum": 0.15, "maximum": 0.95},
                    "threat_dist": {"type": "number", "minimum": 0.15, "maximum": 1.0},
                    "alive_max": {"type": "integer", "minimum": 2, "maximum": 5},
                    "max_window_steps": {"type": "integer", "minimum": 4, "maximum": 80},
                },
                "required": [
                    "kind",
                    "min_spread",
                    "max_spread",
                    "rally_radius",
                    "hp_thresh",
                    "threat_dist",
                    "alive_max",
                    "max_window_steps",
                ],
                "additionalProperties": False,
            },
            "roles": {
                "type": "object",
                "properties": {
                    "primary_role": {"type": "string", "enum": list(PRIMARY_ROLES)},
                    "support_mode": {"type": "string", "enum": list(SUPPORT_MODES)},
                    "train_support_separately": {"type": "boolean"},
                },
                "required": ["primary_role", "support_mode", "train_support_separately"],
                "additionalProperties": False,
            },
            "reward_weights": {
                "type": "object",
                "properties": {
                    "w_team_outcome": {"type": "number", "minimum": 0.2, "maximum": 4.0},
                    "w_survival_hp": {"type": "number", "minimum": 0.0, "maximum": 3.0},
                    "w_spacing_or_rally": {"type": "number", "minimum": 0.0, "maximum": 3.0},
                    "w_focus_damage": {"type": "number", "minimum": 0.0, "maximum": 3.0},
                },
                "required": ["w_team_outcome", "w_survival_hp", "w_spacing_or_rally", "w_focus_damage"],
                "additionalProperties": False,
            },
            "handover": {
                "type": "object",
                "properties": {
                    "reset_successor_gru": {"type": "boolean"},
                    "exit_on_contact": {"type": "boolean"},
                    "max_hp_drop_abort": {"type": "number", "minimum": 0.05, "maximum": 1.0},
                },
                "required": ["reset_successor_gru", "exit_on_contact", "max_hp_drop_abort"],
                "additionalProperties": False,
            },
            "need": {"type": "string", "minLength": 8},
            "expected_team_change": {"type": "string", "minLength": 8},
        },
        "required": [
            "skill_name",
            "skill_class",
            "target_scope",
            "focused_workers",
            "trigger",
            "roles",
            "reward_weights",
            "handover",
            "need",
            "expected_team_change",
        ],
        "additionalProperties": False,
    }


def validate_contract_semantics(contract: Dict[str, Any]) -> None:
    """Validate both JSON schema AND cross-field execution coherence (no contradictory specs)."""
    Draft202012Validator(functional_contract_schema()).validate(contract)
    scls = contract["skill_class"]
    tk = contract["trigger"]["kind"]
    pr = contract["roles"]["primary_role"]
    sm = contract["roles"]["support_mode"]
    if contract["trigger"]["min_spread"] > contract["trigger"]["max_spread"]:
        raise ValueError("trigger.min_spread must be <= trigger.max_spread")
    if scls == "opening_pre":
        if tk != "opening_spread" or pr != "all_allies" or sm != "none":
            raise ValueError("opening_pre requires trigger.kind='opening_spread', primary_role='all_allies', support_mode='none'")
    elif scls == "role_specialist":
        if tk not in ("pressured_ranged", "ranged_on_contact") or pr not in ("pressured_ranged", "all_ranged", "all_melee"):
            raise ValueError(f"role_specialist incompatible trigger={tk} / primary_role={pr}")
        if sm != "none":
            raise ValueError("role_specialist must have support_mode='none' (use cross_role_parallel for coupled support)")
    elif scls == "cross_role_parallel":
        if tk != "pressured_ranged" or pr != "pressured_ranged":
            raise ValueError("cross_role_parallel requires trigger.kind='pressured_ranged' and primary_role='pressured_ranged'")
    elif scls == "phased_handover":
        if tk not in ("first_contact_window", "endgame_low_count") or pr != "all_allies" or sm != "none":
            raise ValueError(f"phased_handover incompatible trigger={tk} / primary={pr} / support={sm}")


# ---------------------------------------------------------------------------
# Built-in Canonical Contract Templates (one per functional class, used as
# clean reference seeds / P4 static baseline / unit-test fixtures)
# ---------------------------------------------------------------------------

def canonical_contract_opening_pre(target_scope: str = "spread_balanced") -> Dict[str, Any]:
    return dict(
        skill_name="pre_cohesive_rally",
        skill_class="opening_pre",
        target_scope=target_scope,
        focused_workers=12,
        trigger=dict(
            kind="opening_spread",
            min_spread=6.0,
            max_spread=28.0,
            rally_radius=4.2,
            hp_thresh=0.65,
            threat_dist=0.55,
            alive_max=5,
            max_window_steps=14,
        ),
        roles=dict(primary_role="all_allies", support_mode="none", train_support_separately=False),
        reward_weights=dict(w_team_outcome=1.5, w_survival_hp=0.6, w_spacing_or_rally=0.8, w_focus_damage=0.2),
        handover=dict(reset_successor_gru=True, exit_on_contact=True, max_hp_drop_abort=0.18),
        need="Dispersed balanced openings enter contact fragmented (engage_spread ~0.75), reducing focus fire.",
        expected_team_change="Tighten team formation before contact inside spread_balanced without harming compact openings.",
    )


def canonical_contract_role_specialist(target_scope: str = "compact_balanced") -> Dict[str, Any]:
    return dict(
        skill_name="role_ranged_antisplash",
        skill_class="role_specialist",
        target_scope=target_scope,
        focused_workers=12,
        trigger=dict(
            kind="ranged_on_contact",
            min_spread=0.0,
            max_spread=35.0,
            rally_radius=4.0,
            hp_thresh=0.70,
            threat_dist=0.55,
            alive_max=5,
            max_window_steps=18,
        ),
        roles=dict(primary_role="all_ranged", support_mode="none", train_support_separately=False),
        reward_weights=dict(w_team_outcome=1.5, w_survival_hp=0.8, w_spacing_or_rally=0.5, w_focus_damage=0.5),
        handover=dict(reset_successor_gru=False, exit_on_contact=False, max_hp_drop_abort=0.80),
        need="Compact balanced losses suffer early first death (step ~14.5) and heavy splash multi-drops on clumped ranged units.",
        expected_team_change="Train ranged units (Stalker/Colossus) to spread slightly and kite while Zealots keep frozen backbone tanking.",
    )


def canonical_contract_cross_role_parallel(
    target_scope: str = "balanced",
    support_mode: str = "nearest_melee",
) -> Dict[str, Any]:
    return dict(
        skill_name="xrole_peel_and_screen",
        skill_class="cross_role_parallel",
        target_scope=target_scope,
        focused_workers=12,
        trigger=dict(
            kind="pressured_ranged",
            min_spread=0.0,
            max_spread=35.0,
            rally_radius=4.0,
            hp_thresh=0.65,
            threat_dist=0.55,
            alive_max=5,
            max_window_steps=12,
        ),
        roles=dict(primary_role="pressured_ranged", support_mode=support_mode, train_support_separately=True),
        reward_weights=dict(w_team_outcome=1.5, w_survival_hp=0.8, w_spacing_or_rally=0.5, w_focus_damage=0.5),
        handover=dict(reset_successor_gru=False, exit_on_contact=False, max_hp_drop_abort=0.80),
        need="Pressured Stalkers/Colossi die early when teammates either ignore pursuers or over-commit everyone off focus fire.",
        expected_team_change="Role A (pressured ranged) disengages while Role B (configurable support) screens pursuers and Role C holds backbone DPS.",
    )


def canonical_contract_phased_handover(
    target_scope: str = "all",
    phase_kind: str = "endgame_low_count",
) -> Dict[str, Any]:
    if phase_kind == "endgame_low_count":
        return dict(
            skill_name="phase_endgame_clutch",
            skill_class="phased_handover",
            target_scope=target_scope,
            focused_workers=8,
            trigger=dict(
                kind="endgame_low_count",
                min_spread=0.0,
                max_spread=35.0,
                rally_radius=4.0,
                hp_thresh=0.65,
                threat_dist=0.55,
                alive_max=3,
                max_window_steps=60,
            ),
            roles=dict(primary_role="all_allies", support_mode="none", train_support_separately=False),
            reward_weights=dict(w_team_outcome=2.0, w_survival_hp=0.4, w_spacing_or_rally=0.2, w_focus_damage=0.6),
            handover=dict(reset_successor_gru=False, exit_on_contact=False, max_hp_drop_abort=1.0),
            need="75-81% of remaining backbone losses are close late-game skirmishes (alive <= 3, return >= 12).",
            expected_team_change="Hand over small-squad endgame control (alive <= 3) to a clutch finisher trained on real late-battle states.",
        )
    return dict(
        skill_name="phase_first_contact_burst",
        skill_class="phased_handover",
        target_scope=target_scope,
        focused_workers=12,
        trigger=dict(
            kind="first_contact_window",
            min_spread=0.0,
            max_spread=35.0,
            rally_radius=4.0,
            hp_thresh=0.65,
            threat_dist=0.55,
            alive_max=5,
            max_window_steps=16,
        ),
        roles=dict(primary_role="all_allies", support_mode="none", train_support_separately=False),
        reward_weights=dict(w_team_outcome=1.5, w_survival_hp=0.6, w_spacing_or_rally=0.3, w_focus_damage=0.8),
        handover=dict(reset_successor_gru=False, exit_on_contact=False, max_hp_drop_abort=0.85),
        need="Decisive unit losses often occur within the first 15 steps after initial contact.",
        expected_team_change="Specialized first-contact burst controller wins the opening trade and hands cleanly back to backbone.",
    )


# ---------------------------------------------------------------------------
# Observable Mid-Episode Trigger Detection & Strict Role Partitioning
# ---------------------------------------------------------------------------

def any_enemy_visible(obs: np.ndarray, race: str = "protoss") -> bool:
    vis, _ = per_enemy_visibility_and_vitality(obs, race)
    return bool(np.any(vis))


def detect_pressured_ranged(
    obs: np.ndarray,
    hp_thresh: float,
    threat_dist: float,
    race: str = "protoss",
) -> Optional[int]:
    """Detect the highest-priority pressured RANGED unit (Colossus/Stalker only — never Zealot!)."""
    n = int(obs.shape[0])
    _, vit, alive = extract_ally_xy_vit(obs, race)
    utypes = _extract_unit_types(obs, race)  # 0=stalker, 1=zealot, 2=colossus
    ne_dist, _, _ = _nearest_visible_enemy_per_agent(obs, race)
    cands: List[Tuple[int, float, float, int]] = []
    for i in range(n):
        if not bool(alive[i]):
            continue
        if int(utypes[i]) == 1:  # Never trigger ranged peel on a frontline Zealot!
            continue
        if float(vit[i]) <= hp_thresh and float(ne_dist[i]) <= threat_dist:
            # Prefer Colossus (utype==2 -> priority 0), then lowest vitality, then closest enemy
            prio = 0 if int(utypes[i]) == 2 else 1
            cands.append((prio, round(float(vit[i]), 5), round(float(ne_dist[i]), 5), i))
    if not cands:
        return None
    cands.sort()
    return int(cands[0][3])


def build_role_partition(
    obs: np.ndarray,
    primary_role: str,
    support_mode: str,
    primary_id: Optional[int] = None,
    race: str = "protoss",
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Return strictly disjoint (primary_mask, support_mask, backbone_mask) of shape [n_agents].

    Verified with `resolve_roles` so every agent belongs to exactly ONE role at every step.
    """
    n = int(obs.shape[0])
    xy, vit, alive = extract_ally_xy_vit(obs, race)
    utypes = _extract_unit_types(obs, race)  # 0=stalker, 1=zealot, 2=colossus

    p_mask = np.zeros(n, dtype=bool)
    s_mask = np.zeros(n, dtype=bool)

    if primary_role == "all_allies":
        p_mask[:] = True
    elif primary_role == "all_ranged":
        for i in range(n):
            if bool(alive[i]) and int(utypes[i]) != 1:
                p_mask[i] = True
    elif primary_role == "all_melee":
        for i in range(n):
            if bool(alive[i]) and int(utypes[i]) == 1:
                p_mask[i] = True
    elif primary_role == "pressured_ranged":
        if primary_id is not None and 0 <= primary_id < n and bool(alive[primary_id]):
            p_mask[primary_id] = True
    else:
        raise ValueError(f"Unknown primary_role: {primary_role}")

    # Support role assignment (strictly disjoint from primary_mask!)
    others = [i for i in range(n) if (not p_mask[i]) and bool(alive[i])]
    if support_mode == "none" or not others:
        pass
    elif support_mode == "all_melee":
        for i in others:
            if int(utypes[i]) == 1:
                s_mask[i] = True
    elif support_mode in ("nearest_melee", "nearest_ally"):
        anchor_xy = xy[primary_id] if (primary_id is not None and 0 <= primary_id < n) else xy[p_mask].mean(axis=0) if np.any(p_mask) else xy.mean(axis=0)
        pool = [i for i in others if int(utypes[i]) == 1] if support_mode == "nearest_melee" else others
        if pool:
            pool.sort(key=lambda idx: (round(float(np.linalg.norm(xy[idx] - anchor_xy)), 5), -round(float(vit[idx]), 5), idx))
            s_mask[pool[0]] = True
    else:
        raise ValueError(f"Unknown support_mode: {support_mode}")

    b_mask = ~(p_mask | s_mask)
    # Enforce strict disjoint partition invariant
    resolve_roles(
        {
            "primary": [bool(x) for x in p_mask],
            "support": [bool(x) for x in s_mask],
            "backbone": [bool(x) for x in b_mask],
        },
        n,
    )
    return p_mask, s_mask, b_mask


def check_trigger_predicate(
    contract: Dict[str, Any],
    obs: np.ndarray,
    opening_info: Dict[str, Any],
    step_idx: int,
    ever_saw_enemy: bool,
    already_used_this_ep: bool,
    race: str = "protoss",
) -> Tuple[bool, Optional[int]]:
    """Evaluate contract's trigger predicate strictly from public observations.

    Returns (should_trigger, primary_unit_id_or_None).
    """
    if already_used_this_ep:
        return False, None
    trig = contract["trigger"]
    kind = str(trig["kind"])
    xy, _, alive = extract_ally_xy_vit(obs, race)
    n_alive = int(alive.sum())
    if n_alive <= 0:
        return False, None

    if kind == "opening_spread":
        if step_idx != 0:
            return False, None
        sp_d = float(opening_info["max_ally_spread"])
        if float(trig["min_spread"]) <= sp_d <= float(trig["max_spread"]):
            return True, None
        return False, None

    if kind == "pressured_ranged":
        pid = detect_pressured_ranged(obs, float(trig["hp_thresh"]), float(trig["threat_dist"]), race)
        return (pid is not None), pid

    if kind == "ranged_on_contact":
        if not any_enemy_visible(obs, race):
            return False, None
        utypes = _extract_unit_types(obs, race)
        has_ranged = any(bool(alive[i]) and int(utypes[i]) != 1 for i in range(obs.shape[0]))
        return has_ranged, None

    if kind == "first_contact_window":
        return any_enemy_visible(obs, race), None

    if kind == "endgame_low_count":
        if ever_saw_enemy and (1 <= n_alive <= int(trig["alive_max"])):
            return True, None
        return False, None

    raise ValueError(f"Unknown trigger kind: {kind}")


# ---------------------------------------------------------------------------
# Clean Visibility-Safe Functional Skill Window Tracker & Verifier
# ---------------------------------------------------------------------------

class FunctionalSkillWindow:
    """Tracks one active execution of a V6 functional skill from entry to handover.

    Guarantees:
      - Enemy damage is computed STRICTLY on enemy slots visible at BOTH t-1 and t.
        Vanishing enemies contribute 0.0 damage and increment `unknown_disappear_events`.
      - Computes clean per-step contract shaping reward + explicit handover termination +
        local functional verification metrics.
    """

    def __init__(
        self,
        contract: Dict[str, Any],
        init_obs: np.ndarray,
        primary_id: Optional[int] = None,
        override_support_mode: Optional[str] = None,
        race: str = "protoss",
    ):
        validate_contract_semantics(contract)
        self.contract = contract
        self.race = race
        self.n_agents = int(init_obs.shape[0])
        self.primary_id = primary_id
        self.support_mode = str(override_support_mode if override_support_mode is not None else contract["roles"]["support_mode"])
        self.primary_role = str(contract["roles"]["primary_role"])

        self.p_mask, self.s_mask, self.b_mask = build_role_partition(
            init_obs, self.primary_role, self.support_mode, primary_id=primary_id, race=race
        )
        self.t = 0
        self.rally_hold = 0
        self.exit_reason = "active"

        xy, vit, alive = extract_ally_xy_vit(init_obs, race)
        self.prev_xy = xy.copy()
        self.prev_vit = vit.copy()
        self.prev_alive = alive.copy()
        self.init_team_vit = float(vit[alive].mean()) if np.any(alive) else 0.0
        self.init_centroid_dist = self._max_centroid_dist(xy, alive)
        self.prev_centroid_dist = self.init_centroid_dist
        self.init_primary_alive = int((self.p_mask & alive).sum())
        self.prev_en_vis, self.prev_en_vit = per_enemy_visibility_and_vitality(init_obs, race)
        self.init_visible_enemies = int(self.prev_en_vis.sum())

        self.cum_tracked_enemy_dmg = 0.0
        self.unknown_disappear_events = 0
        self.primary_agent_steps = 0
        self.support_person_steps = 0
        self.cum_shaping_reward = 0.0

    @staticmethod
    def _max_centroid_dist(xy: np.ndarray, alive: np.ndarray) -> float:
        live = xy[alive] if np.any(alive) else xy
        if len(live) == 0:
            return 0.0
        return float(np.linalg.norm(live - live.mean(axis=0), axis=1).max())

    @staticmethod
    def _mean_min_ally_dist(xy: np.ndarray, mask: np.ndarray, alive: np.ndarray) -> float:
        idxs = np.where(mask & alive)[0]
        live = np.where(alive)[0]
        if len(idxs) == 0 or len(live) <= 1:
            return 2.5
        dists = []
        for i in idxs:
            others = [j for j in live if j != i]
            if others:
                dists.append(float(np.min(np.linalg.norm(xy[others] - xy[i], axis=1))))
        return float(np.mean(dists)) if dists else 2.5

    def step(self, next_obs: np.ndarray, env_done: bool) -> Tuple[float, bool, Dict[str, Any]]:
        """Update tracker on transition to next_obs; returns (shaping_reward, window_done, info)."""
        self.t += 1
        xy, vit, alive = extract_ally_xy_vit(next_obs, self.race)
        en_vis, en_vit = per_enemy_visibility_and_vitality(next_obs, self.race)

        # Clean visibility-safe continuous enemy damage tracking (ZERO fake damage on disappearance!)
        step_en_dmg = 0.0
        for j in range(len(en_vis)):
            if bool(self.prev_en_vis[j]) and bool(en_vis[j]):
                step_en_dmg += max(0.0, float(self.prev_en_vit[j] - en_vit[j]))
            elif bool(self.prev_en_vis[j]) and (not bool(en_vis[j])):
                self.unknown_disappear_events += 1
        self.cum_tracked_enemy_dmg += step_en_dmg

        # Active person-step accounting
        self.primary_agent_steps += int((self.p_mask & self.prev_alive).sum())
        self.support_person_steps += int((self.s_mask & self.prev_alive).sum())

        # Vitality delta on primary role & whole team
        p_idx = np.where(self.p_mask)[0]
        prev_p_vit = float(self.prev_vit[p_idx].mean()) if len(p_idx) else 0.0
        curr_p_vit = float(vit[p_idx].mean()) if len(p_idx) else 0.0
        p_vit_loss = max(0.0, prev_p_vit - curr_p_vit)
        team_vit_now = float(vit[alive].mean()) if np.any(alive) else 0.0
        team_hp_drop = max(0.0, self.init_team_vit - team_vit_now)

        # Class-specific geometric / spacing shaping term
        scls = self.contract["skill_class"]
        trig = self.contract["trigger"]
        rw = self.contract["reward_weights"]
        ho = self.contract["handover"]

        cur_cdist = self._max_centroid_dist(xy, alive)
        if scls == "opening_pre":
            # Reward centroid convergence progress
            geom_term = float(np.clip((self.prev_centroid_dist - cur_cdist) / 4.0, -0.5, 0.5))
            if cur_cdist <= float(trig["rally_radius"]):
                self.rally_hold += 1
            else:
                self.rally_hold = 0
        elif scls in ("role_specialist", "cross_role_parallel"):
            # Reward anti-splash spacing (target ~2.2 units between ranged & neighbors) + threat separation
            prev_sp = self._mean_min_ally_dist(self.prev_xy, self.p_mask, self.prev_alive)
            cur_sp = self._mean_min_ally_dist(xy, self.p_mask, alive)
            prev_clump_pen = max(0.0, 2.2 - prev_sp)
            cur_clump_pen = max(0.0, 2.2 - cur_sp)
            geom_term = float(np.clip((prev_clump_pen - cur_clump_pen) * 0.5, -0.3, 0.3))
        else:
            # phased_handover: mild survival & positioning term
            geom_term = 0.0

        shaping = (
            float(rw["w_spacing_or_rally"]) * geom_term
            + float(rw["w_focus_damage"]) * float(np.clip(step_en_dmg, 0.0, 2.0)) * 0.5
            - float(rw["w_survival_hp"]) * p_vit_loss * 1.5
        )
        self.cum_shaping_reward += shaping

        # Check explicit handover / termination predicates
        win_done = False
        if env_done:
            win_done = True
            self.exit_reason = "episode_end"
        elif scls == "opening_pre" and self.rally_hold >= 2:
            win_done = True
            self.exit_reason = "rally_converged"
        elif bool(ho["exit_on_contact"]) and bool(np.any(en_vis)):
            win_done = True
            self.exit_reason = "early_contact"
        elif team_hp_drop >= float(ho["max_hp_drop_abort"]):
            win_done = True
            self.exit_reason = "hp_drop_abort"
        elif (self.primary_role == "pressured_ranged") and (self.primary_id is not None) and (not bool(alive[self.primary_id])):
            win_done = True
            self.exit_reason = "primary_died"
        elif self.t >= int(trig["max_window_steps"]):
            win_done = True
            self.exit_reason = "horizon_done"

        # Refresh dynamic role masks for alive agents if continuing (keep primary_id fixed for pressured_ranged)
        self.prev_xy = xy.copy()
        self.prev_vit = vit.copy()
        self.prev_alive = alive.copy()
        self.prev_centroid_dist = cur_cdist
        self.prev_en_vis = en_vis
        self.prev_en_vit = en_vit

        local_ok = self._evaluate_local_success(cur_cdist, team_hp_drop, alive)
        info = dict(
            t=self.t,
            exit_reason=self.exit_reason,
            local_success=local_ok,
            cum_tracked_enemy_dmg=round(self.cum_tracked_enemy_dmg, 4),
            unknown_disappear_events=int(self.unknown_disappear_events),
            primary_agent_steps=int(self.primary_agent_steps),
            support_person_steps=int(self.support_person_steps),
            spread_reduction=round((self.init_centroid_dist - cur_cdist) / max(1e-5, self.init_centroid_dist), 4),
            team_hp_drop=round(team_hp_drop, 4),
        )
        return float(shaping), win_done, info

    def _evaluate_local_success(self, cur_cdist: float, team_hp_drop: float, alive: np.ndarray) -> bool:
        scls = self.contract["skill_class"]
        if scls == "opening_pre":
            return (self.rally_hold >= 2 or cur_cdist <= float(self.contract["trigger"]["rally_radius"])) and (team_hp_drop <= 0.15)
        if scls in ("role_specialist", "cross_role_parallel"):
            if self.primary_id is not None:
                return bool(alive[self.primary_id]) and (team_hp_drop <= 0.30)
            p_alive_now = int((self.p_mask & alive).sum())
            return (p_alive_now >= self.init_primary_alive) and (self.cum_tracked_enemy_dmg >= 0.25)
        # phased_handover: local metric = positive tracked enemy damage & bounded ally loss
        return (self.cum_tracked_enemy_dmg >= 0.50) and (int(alive.sum()) >= 1)
