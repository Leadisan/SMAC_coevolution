"""BiCoSkill V15 Multi-Group Parallel Tactical Scheduler with 4-Stage Funnel & Handover Telemetry.

Key capabilities:
  1. 100% Skill-Composed Execution (`backbone_agent_steps == 0` invariant across all episodes).
  2. Finite-Horizon & Repeatable Dynamic Rules (`max_rule_steps_per_ep`, `min_dwell_steps`, urgent overrides)
     so pre-contact rendezvous or mid-fight peel+cover skills cleanly hand over control to successor skills!
  3. Parallel Disjoint Multi-Group Assignments (`pressured_unit` + `nearest_healthy_ally_to_pressured` +
     `remaining_allies` executing distinct skills/roles/goals on the same timestep).
  4. Built-in 4-Stage Tactical Reachability Funnel (`F1 Cohesive Contact -> F2 Sync Multi-Shooter Volley ->
     F3 Mid-Fight Positive Trade -> F4 Win`), monotonic enemy vitality tracker (zero sight-reentry double-count),
     per-skill `[t_in, t_out]` window trade vs 8-step post-handover survival drop, and compact step digests
     for fast pre-training co-activation validation!
"""
from __future__ import annotations

import hashlib
import json
from collections import Counter, defaultdict, deque
from typing import Any, Deque, Dict, List, Optional, Sequence, Tuple

import numpy as np
import torch
import torch.nn.functional as F

from paper_coev.coev_v15.features_v15 import (
    GOAL_DIM_V15,
    GOAL_MODES_V15,
    PRIMITIVE_K0_SKILLS_V15,
    ROLE_TO_ID_V15,
    ROLES_V15,
    TRUNK_RHYTHM_DIM_V15,
    act_k0_primitive_v15,
    compute_public_trunk_rhythm_v15,
    compute_skill_goal_vec_v15,
    extract_live_state_v15,
)
from paper_coev.coev_v61.contracts_v61 import CELLS, opening_info_from_obs

PHASES_V15: Tuple[str, ...] = (
    "any",
    "pre_contact",
    "first_contact",
    "mid_battle",
    "endgame_low_count",
)

PRESSURE_MODES_V15: Tuple[str, ...] = (
    "none",
    "ranged_only",
    "any_unit",
)

GROUP_SELECTORS_V15: Tuple[str, ...] = (
    "pressured_unit",
    "nearest_healthy_ally_to_pressured",
    "nearest_melee_to_pressured",
    "isolated_ally",
    "nearest_ally_to_isolated",
    "all_melee",
    "all_ranged",
    "colossus_only",
    "low_hp_allies",
    "high_hp_allies",
    "out_of_range_allies",
    "remaining_allies",
)


def tactical_program_v15_schema(available_skill_ids: Sequence[str]) -> Dict[str, Any]:
    """Strict JSON Schema for BiCoSkill V15 multi-group `TacticalProgramV15` proposals."""
    sk_enum = sorted(set(str(s) for s in available_skill_ids))
    assign_item = {
        "type": "object",
        "properties": {
            "group": {"type": "string", "enum": list(GROUP_SELECTORS_V15)},
            "skill_id": {"type": "string", "enum": sk_enum},
            "role": {"type": "string", "enum": list(ROLES_V15)},
            "goal_mode": {"type": "string", "enum": list(GOAL_MODES_V15)},
        },
        "required": ["group", "skill_id", "role", "goal_mode"],
        "additionalProperties": False,
    }
    rule_item = {
        "type": "object",
        "properties": {
            "rule_id": {"type": "string", "minLength": 1, "maxLength": 48},
            "when": {
                "type": "object",
                "properties": {
                    "opening_cells": {
                        "type": "array",
                        "minItems": 1,
                        "uniqueItems": True,
                        "items": {"type": "string", "enum": list(CELLS)},
                    },
                    "phase": {"type": "string", "enum": list(PHASES_V15)},
                    "min_live_spread": {"type": "number", "minimum": 0.0, "maximum": 35.0},
                    "max_live_spread": {"type": "number", "minimum": 0.0, "maximum": 40.0},
                    "pressured_mode": {"type": "string", "enum": list(PRESSURE_MODES_V15)},
                    "hp_thresh": {"type": "number", "minimum": 0.30, "maximum": 0.92},
                    "threat_dist": {"type": "number", "minimum": 0.30, "maximum": 0.98},
                    "require_isolated_ally": {"type": "boolean"},
                    "require_sync_volley_ready": {"type": "boolean"},
                    "require_enemy_splash_or_clump": {"type": "boolean"},
                    "require_low_hp_enemy": {"type": "boolean"},
                    "min_alive_allies": {"type": "integer", "minimum": 1, "maximum": 6},
                    "max_alive_allies": {"type": "integer", "minimum": 1, "maximum": 6},
                    "max_rule_steps_per_ep": {"type": "integer", "minimum": 2, "maximum": 200},
                },
                "required": [
                    "opening_cells",
                    "phase",
                    "min_live_spread",
                    "max_live_spread",
                    "pressured_mode",
                    "hp_thresh",
                    "threat_dist",
                    "require_isolated_ally",
                    "require_sync_volley_ready",
                    "require_enemy_splash_or_clump",
                    "require_low_hp_enemy",
                    "min_alive_allies",
                    "max_alive_allies",
                    "max_rule_steps_per_ep",
                ],
                "additionalProperties": False,
            },
            "assignments": {"type": "array", "minItems": 1, "maxItems": 4, "items": assign_item},
        },
        "required": ["rule_id", "when", "assignments"],
        "additionalProperties": False,
    }
    single_prog = {
        "type": "object",
        "properties": {
            "plan_name": {"type": "string", "minLength": 2, "maxLength": 64},
            "rationale": {"type": "string", "minLength": 12},
            "min_dwell_steps": {"type": "integer", "minimum": 1, "maximum": 8},
            "default_fallback": {
                "type": "object",
                "properties": {
                    "skill_id": {"type": "string", "enum": sk_enum},
                    "role": {"type": "string", "enum": list(ROLES_V15)},
                    "goal_mode": {"type": "string", "enum": list(GOAL_MODES_V15)},
                },
                "required": ["skill_id", "role", "goal_mode"],
                "additionalProperties": False,
            },
            "tactical_rules": {"type": "array", "minItems": 1, "maxItems": 10, "items": rule_item},
        },
        "required": ["plan_name", "rationale", "min_dwell_steps", "default_fallback", "tactical_rules"],
        "additionalProperties": False,
    }
    return {
        "type": "object",
        "properties": {
            "diagnosis_summary": {"type": "string", "minLength": 15},
            "candidate_programs": {"type": "array", "minItems": 1, "maxItems": 3, "items": single_prog},
        },
        "required": ["diagnosis_summary", "candidate_programs"],
        "additionalProperties": False,
    }


def make_when_v15(
    *,
    opening_cells: Sequence[str] = CELLS,
    phase: str = "any",
    min_live_spread: float = 0.0,
    max_live_spread: float = 40.0,
    pressured_mode: str = "none",
    hp_thresh: float = 0.68,
    threat_dist: float = 0.65,
    require_isolated_ally: bool = False,
    require_sync_volley_ready: bool = False,
    require_enemy_splash_or_clump: bool = False,
    require_low_hp_enemy: bool = False,
    min_alive_allies: int = 1,
    max_alive_allies: int = 6,
    max_rule_steps_per_ep: int = 200,
) -> Dict[str, Any]:
    return dict(
        opening_cells=list(opening_cells),
        phase=str(phase),
        min_live_spread=float(min_live_spread),
        max_live_spread=float(max_live_spread),
        pressured_mode=str(pressured_mode),
        hp_thresh=float(hp_thresh),
        threat_dist=float(threat_dist),
        require_isolated_ally=bool(require_isolated_ally),
        require_sync_volley_ready=bool(require_sync_volley_ready),
        require_enemy_splash_or_clump=bool(require_enemy_splash_or_clump),
        require_low_hp_enemy=bool(require_low_hp_enemy),
        min_alive_allies=int(min_alive_allies),
        max_alive_allies=int(max_alive_allies),
        max_rule_steps_per_ep=int(max_rule_steps_per_ep),
    )


def sanitize_program_v15(program: Dict[str, Any]) -> Dict[str, Any]:
    p = json.loads(json.dumps(program))
    p["min_dwell_steps"] = int(np.clip(int(p.get("min_dwell_steps", 2)), 1, 8))
    for r in p["tactical_rules"]:
        w = r["when"]
        if w["min_live_spread"] > w["max_live_spread"]:
            w["min_live_spread"], w["max_live_spread"] = w["max_live_spread"], w["min_live_spread"]
        if w["min_alive_allies"] > w["max_alive_allies"]:
            w["min_alive_allies"], w["max_alive_allies"] = w["max_alive_allies"], w["min_alive_allies"]
        w["max_rule_steps_per_ep"] = int(np.clip(int(w.get("max_rule_steps_per_ep", 200)), 2, 200))
    return p


def default_k0_primitive_program_v15() -> Dict[str, Any]:
    """Strictly reactive 3-primitive demo program (NO pre-contact muster, NO rescue, NO peel+cover!)."""
    return dict(
        plan_name="k0_reactive_primitives",
        rationale="Minimal reactive local combat primitives: frontline advance/screen, ranged cooldown kite, low-HP focus.",
        min_dwell_steps=2,
        default_fallback=dict(skill_id="prim_focus_fire", role="primary", goal_mode="weakest_enemy"),
        tactical_rules=[
            dict(
                rule_id="r_low_hp_finish",
                when=make_when_v15(require_low_hp_enemy=True),
                assignments=[
                    dict(group="all_melee", skill_id="prim_frontline_screen", role="frontline", goal_mode="weakest_enemy"),
                    dict(group="remaining_allies", skill_id="prim_focus_fire", role="ranged_dps", goal_mode="weakest_enemy"),
                ],
            ),
            dict(
                rule_id="r_reactive_split",
                when=make_when_v15(phase="any"),
                assignments=[
                    dict(group="all_melee", skill_id="prim_frontline_screen", role="frontline", goal_mode="frontline_intercept"),
                    dict(group="remaining_allies", skill_id="prim_kite_cooldown", role="ranged_dps", goal_mode="weakest_enemy"),
                ],
            ),
        ],
    )


def default_k0_program_v15() -> Dict[str, Any]:
    """True reactive neural K0 program (slots 0..2 ONLY: focus_fire, kite_cooldown, frontline_screen)."""
    return dict(
        plan_name="k0_reactive_neural_default",
        rationale="Reactive K0 baseline over 3 foundational combat skills without pre-contact muster, rescue, or peel+cover.",
        min_dwell_steps=2,
        default_fallback=dict(skill_id="sk_focus_fire", role="primary", goal_mode="weakest_enemy"),
        tactical_rules=[
            dict(
                rule_id="r_low_hp_finish",
                when=make_when_v15(require_low_hp_enemy=True),
                assignments=[
                    dict(group="all_melee", skill_id="sk_frontline_screen", role="frontline", goal_mode="weakest_enemy"),
                    dict(group="remaining_allies", skill_id="sk_focus_fire", role="ranged_dps", goal_mode="weakest_enemy"),
                ],
            ),
            dict(
                rule_id="r_reactive_split",
                when=make_when_v15(phase="any"),
                assignments=[
                    dict(group="all_melee", skill_id="sk_frontline_screen", role="frontline", goal_mode="frontline_intercept"),
                    dict(group="remaining_allies", skill_id="sk_kite_cooldown", role="ranged_dps", goal_mode="weakest_enemy"),
                ],
            ),
        ],
    )


def _find_pressured_unit_v15(
    st: Dict[str, Any],
    pressured_mode: str,
    hp_thresh: float,
    threat_dist: float,
) -> Optional[int]:
    if pressured_mode == "ranged_only":
        for _prio, eff_vit, nd_i, idx in st["pressured_ranged_cands"]:
            if eff_vit <= hp_thresh and nd_i <= threat_dist:
                return int(idx)
        return None
    if pressured_mode == "any_unit":
        for eff_vit, nd_i, idx in st["pressured_any_cands"]:
            if eff_vit <= hp_thresh and nd_i <= threat_dist:
                return int(idx)
        return None
    return None


def rule_matches_live_state_v15(
    when: Dict[str, Any],
    st: Dict[str, Any],
    rule_steps_used: int = 0,
) -> Tuple[bool, Optional[int]]:
    if rule_steps_used >= int(when.get("max_rule_steps_per_ep", 200)):
        return False, None
    if st["opening_cell"] not in when["opening_cells"]:
        return False, None
    ph = str(when["phase"])
    if ph != "any" and st["phase"] != ph:
        return False, None
    sp = float(st["live_spread"])
    if not (float(when["min_live_spread"]) <= sp <= float(when["max_live_spread"])):
        return False, None
    ac = int(st["alive_count"])
    if not (int(when["min_alive_allies"]) <= ac <= int(when["max_alive_allies"])):
        return False, None
    if bool(when["require_isolated_ally"]) and st["isolated_ally_id"] is None:
        return False, None
    if bool(when["require_sync_volley_ready"]) and not bool(st["sync_volley_ready"]):
        return False, None
    if bool(when["require_enemy_splash_or_clump"]):
        if not (bool(st["enemy_splash_visible"]) or float(st["min_ally_spacing"]) < 1.95):
            return False, None
    if bool(when["require_low_hp_enemy"]) and not bool(st["low_hp_enemy_visible"]):
        return False, None
    pm = str(when.get("pressured_mode", "none"))
    pr_id = _find_pressured_unit_v15(st, pm if pm != "none" else "any_unit", float(when["hp_thresh"]), float(when["threat_dist"]))
    if pm != "none":
        req_id = _find_pressured_unit_v15(st, pm, float(when["hp_thresh"]), float(when["threat_dist"]))
        if req_id is None:
            return False, None
        pr_id = req_id
    return True, pr_id


def rule_matches_step_digest_v15(
    when: Dict[str, Any],
    dig: Dict[str, Any],
    rule_steps_used: int = 0,
) -> bool:
    """Fast pure-CPU replay matcher on compact `public_step_digest` records."""
    if rule_steps_used >= int(when.get("max_rule_steps_per_ep", 200)):
        return False
    if dig["cell"] not in when["opening_cells"]:
        return False
    ph = str(when["phase"])
    if ph != "any" and dig["ph"] != ph:
        return False
    if not (float(when["min_live_spread"]) <= float(dig["sp"]) <= float(when["max_live_spread"])):
        return False
    if not (int(when["min_alive_allies"]) <= int(dig["ac"]) <= int(when["max_alive_allies"])):
        return False
    if bool(when["require_isolated_ally"]) and not bool(dig["iso"]):
        return False
    if bool(when["require_sync_volley_ready"]) and not bool(dig["sv"]):
        return False
    if bool(when["require_enemy_splash_or_clump"]) and not bool(dig["spl"]):
        return False
    if bool(when["require_low_hp_enemy"]) and not bool(dig["lhp"]):
        return False
    pm = str(when.get("pressured_mode", "none"))
    if pm == "ranged_only":
        if not (float(dig["r_ev"]) <= float(when["hp_thresh"]) and float(dig["r_ed"]) <= float(when["threat_dist"])):
            return False
    elif pm == "any_unit":
        if not (float(dig["a_ev"]) <= float(when["hp_thresh"]) and float(dig["a_ed"]) <= float(when["threat_dist"])):
            return False
    return True


def resolve_group_assignments_v15(
    rule: Dict[str, Any],
    fallback: Dict[str, Any],
    st: Dict[str, Any],
    pressured_id: Optional[int],
) -> Tuple[List[str], List[str], List[str], List[Optional[int]]]:
    """Assign EVERY agent `0..n-1` to disjoint `(skill_id, role, goal_mode, protectee_id)`."""
    alive = st["alive"]
    n = int(len(alive))
    xy = st["xy"]
    vit = st["vit"]
    utypes = st["utypes"]
    iso_id = st["isolated_ally_id"]
    can_atk = st["can_attack"]

    skill_ids = [str(fallback["skill_id"])] * n
    roles = [str(fallback["role"])] * n
    goal_modes = [str(fallback["goal_mode"])] * n
    protectees: List[Optional[int]] = [None] * n
    assigned = np.zeros(n, dtype=bool)

    def _pick_nearest(anchor_id: Optional[int], melee_only: bool, min_vit: float = 0.0) -> List[int]:
        if anchor_id is None or not bool(alive[anchor_id]):
            return []
        pool = [
            i
            for i in range(n)
            if bool(alive[i])
            and (not assigned[i])
            and i != anchor_id
            and ((not melee_only) or int(utypes[i]) == 1)
            and float(vit[i]) >= min_vit
        ]
        if not pool and min_vit > 0.0:
            return _pick_nearest(anchor_id, melee_only=melee_only, min_vit=0.0)
        if not pool:
            return []
        pool.sort(key=lambda idx: (round(float(np.linalg.norm(xy[idx] - xy[anchor_id])), 5), -round(float(vit[idx]), 5), idx))
        return [pool[0]]

    for a in rule["assignments"]:
        grp = str(a["group"])
        chosen: List[int] = []
        prot_id: Optional[int] = None
        if grp == "pressured_unit":
            if pressured_id is not None and bool(alive[pressured_id]) and not assigned[pressured_id]:
                chosen = [pressured_id]
        elif grp == "nearest_healthy_ally_to_pressured":
            chosen = _pick_nearest(pressured_id, melee_only=False, min_vit=0.45)
            prot_id = pressured_id
        elif grp == "nearest_melee_to_pressured":
            chosen = _pick_nearest(pressured_id, melee_only=True, min_vit=0.35)
            prot_id = pressured_id
        elif grp == "isolated_ally":
            if iso_id is not None and bool(alive[iso_id]) and not assigned[iso_id]:
                chosen = [iso_id]
        elif grp == "nearest_ally_to_isolated":
            chosen = _pick_nearest(iso_id, melee_only=False)
            prot_id = iso_id
        elif grp == "all_melee":
            chosen = [i for i in range(n) if bool(alive[i]) and (not assigned[i]) and int(utypes[i]) == 1]
        elif grp == "all_ranged":
            chosen = [i for i in range(n) if bool(alive[i]) and (not assigned[i]) and int(utypes[i]) != 1]
        elif grp == "colossus_only":
            chosen = [i for i in range(n) if bool(alive[i]) and (not assigned[i]) and int(utypes[i]) == 2]
        elif grp == "low_hp_allies":
            chosen = [i for i in range(n) if bool(alive[i]) and (not assigned[i]) and float(vit[i]) <= 0.55]
        elif grp == "high_hp_allies":
            chosen = [i for i in range(n) if bool(alive[i]) and (not assigned[i]) and float(vit[i]) > 0.55]
        elif grp == "out_of_range_allies":
            chosen = [i for i in range(n) if bool(alive[i]) and (not assigned[i]) and (not bool(can_atk[i]))]
        elif grp == "remaining_allies":
            chosen = [i for i in range(n) if bool(alive[i]) and (not assigned[i])]

        for idx in chosen:
            assigned[idx] = True
            skill_ids[idx] = str(a["skill_id"])
            roles[idx] = str(a["role"])
            goal_modes[idx] = str(a["goal_mode"])
            protectees[idx] = prot_id

    return skill_ids, roles, goal_modes, protectees


class TeamSkillSchedulerV15:
    """Multi-group dynamic skill scheduler with 4-Stage Funnel & Window/Post-Handover telemetry."""

    def __init__(
        self,
        program: Dict[str, Any],
        skill_to_slot: Dict[str, int],
        neural_policy: Optional[torch.nn.Module],
        n_envs: int,
        device: torch.device,
        *,
        race: str = "protoss",
        record_step_digest: bool = True,
    ):
        self.program = sanitize_program_v15(program)
        self.skill_to_slot = dict(skill_to_slot)
        self.policy = neural_policy.eval() if neural_policy is not None else None
        self.n_envs = int(n_envs)
        self.device = device
        self.race = race
        self.record_step_digest = bool(record_step_digest)
        self.min_dwell = int(self.program["min_dwell_steps"])
        self.rules = self.program["tactical_rules"]
        self.fallback = self.program["default_fallback"]

        valid = set(PRIMITIVE_K0_SKILLS_V15) | set(self.skill_to_slot.keys())
        if self.fallback["skill_id"] not in valid:
            raise KeyError(f"Unknown fallback skill_id: {self.fallback['skill_id']}")
        for r in self.rules:
            for a in r["assignments"]:
                if a["skill_id"] not in valid:
                    raise KeyError(f"Unknown skill_id `{a['skill_id']}` in rule `{r['rule_id']}`")

        self.n_agents = 0
        self.n_actions = 0
        self.h_a: Optional[torch.Tensor] = None
        self.last_act: Optional[torch.Tensor] = None

        self.step_idx: List[int] = [0] * self.n_envs
        self.first_contact_step: List[Optional[int]] = [None] * self.n_envs
        self.opening_cell: List[str] = ["compact_balanced"] * self.n_envs
        self.opening_diameter: List[float] = [4.0] * self.n_envs
        self.opening_info: List[Optional[Dict[str, Any]]] = [None] * self.n_envs
        self.cur_rule_idx: List[Optional[int]] = [None] * self.n_envs
        self.dwell_steps: List[int] = [0] * self.n_envs
        self.prev_agent_skills: List[Optional[List[str]]] = [None] * self.n_envs

        self.steps_since_atk: List[np.ndarray] = [np.zeros(5, dtype=np.int32) for _ in range(self.n_envs)]
        self.vit_hist: List[Deque[np.ndarray]] = [deque(maxlen=4) for _ in range(self.n_envs)]
        self.last_actions_int: List[np.ndarray] = [np.zeros(5, dtype=np.int64) for _ in range(self.n_envs)]

        # Monotonic enemy vitality & 4-stage funnel state per worker
        self.en_min_vit: List[Optional[np.ndarray]] = [None] * self.n_envs
        self.prev_team_vit_sum: List[float] = [0.0] * self.n_envs
        self.prev_alive_count: List[int] = [0] * self.n_envs
        self.cum_enemy_vit_removed: List[float] = [0.0] * self.n_envs
        self.reached_F1: List[bool] = [False] * self.n_envs
        self.sync_volley_steps: List[int] = [0] * self.n_envs
        self.reached_F2: List[bool] = [False] * self.n_envs
        self.reached_F3: List[bool] = [False] * self.n_envs
        self.first_death_step: List[Optional[int]] = [None] * self.n_envs
        self.contact_spread: List[Optional[float]] = [None] * self.n_envs

        # Per-skill window & 8-step post-handover trackers
        self.prev_active_skills: List[set] = [set() for _ in range(self.n_envs)]
        self.skill_entry_spread: List[Dict[str, float]] = [{} for _ in range(self.n_envs)]
        self.skill_last_spread: List[Dict[str, float]] = [{} for _ in range(self.n_envs)]
        self.skill_win_stats: List[Dict[str, Dict[str, float]]] = [defaultdict(lambda: defaultdict(float)) for _ in range(self.n_envs)]
        self.post8_timers: List[Dict[str, int]] = [{} for _ in range(self.n_envs)]

        # Standard episode telemetry
        self.skill_steps: List[Counter] = [Counter() for _ in range(self.n_envs)]
        self.skill_invocations: List[Counter] = [Counter() for _ in range(self.n_envs)]
        self.rule_steps: List[Counter] = [Counter() for _ in range(self.n_envs)]
        self.phase_skill_steps: List[Dict[str, Counter]] = [defaultdict(Counter) for _ in range(self.n_envs)]
        self.parallel_group_steps: List[int] = [0] * self.n_envs
        self.total_alive_agent_steps: List[int] = [0] * self.n_envs
        self.total_episode_steps: List[int] = [0] * self.n_envs
        self.step_digests: List[List[Dict[str, Any]]] = [[] for _ in range(self.n_envs)]
        self.act_hashers: List[Any] = [hashlib.sha256() for _ in range(self.n_envs)]

    def _ensure_buffers(self, n_agents: int, n_actions: int) -> None:
        if self.n_agents == n_agents and self.n_actions == n_actions and self.last_act is not None:
            return
        self.n_agents = int(n_agents)
        self.n_actions = int(n_actions)
        self.last_act = torch.zeros(self.n_envs, n_agents, n_actions, device=self.device)
        if self.policy is not None:
            H = int(self.policy.hidden_dim)
            self.h_a = torch.zeros(1, self.n_envs, n_agents, H, device=self.device)

    def reset_env(self, w: int, obs: Optional[np.ndarray] = None, avail: Optional[np.ndarray] = None) -> None:
        n_a = int(obs.shape[0]) if obs is not None else max(5, self.n_agents)
        if obs is not None and avail is not None:
            self._ensure_buffers(n_a, int(avail.shape[1]))
        if self.last_act is not None:
            self.last_act[w].zero_()
        if self.h_a is not None:
            self.h_a[:, w].zero_()

        self.step_idx[w] = 0
        self.first_contact_step[w] = None
        self.opening_info[w] = opening_info_from_obs(obs, avail, self.race) if (obs is not None and avail is not None) else None
        self.opening_cell[w] = str(self.opening_info[w]["cell"]) if self.opening_info[w] is not None else "compact_balanced"
        self.opening_diameter[w] = float(self.opening_info[w].get("ally_max_Spread", 4.0)) if self.opening_info[w] is not None else 4.0
        self.cur_rule_idx[w] = None
        self.dwell_steps[w] = 0
        self.prev_agent_skills[w] = None

        self.steps_since_atk[w] = np.full(n_a, 4, dtype=np.int32)
        self.vit_hist[w] = deque(maxlen=4)
        self.last_actions_int[w] = np.zeros(n_a, dtype=np.int64)

        self.en_min_vit[w] = None
        self.prev_team_vit_sum[w] = float(n_a)
        self.prev_alive_count[w] = n_a
        self.cum_enemy_vit_removed[w] = 0.0
        self.reached_F1[w] = False
        self.sync_volley_steps[w] = 0
        self.reached_F2[w] = False
        self.reached_F3[w] = False
        self.first_death_step[w] = None
        self.contact_spread[w] = None

        self.prev_active_skills[w] = set()
        self.skill_entry_spread[w] = {}
        self.skill_last_spread[w] = {}
        self.skill_win_stats[w] = defaultdict(lambda: defaultdict(float))
        self.post8_timers[w] = {}

        self.skill_steps[w] = Counter()
        self.skill_invocations[w] = Counter()
        self.rule_steps[w] = Counter()
        self.phase_skill_steps[w] = defaultdict(Counter)
        self.parallel_group_steps[w] = 0
        self.total_alive_agent_steps[w] = 0
        self.total_episode_steps[w] = 0
        self.step_digests[w] = []
        self.act_hashers[w] = hashlib.sha256()

    def reset_envs(self, env_indices: Sequence[int], obs_batch: np.ndarray, avail_batch: np.ndarray) -> None:
        for b_i, w in enumerate(env_indices):
            self.reset_env(int(w), obs=obs_batch[b_i], avail=avail_batch[b_i])

    def _update_funnel_and_window_telemetry(self, w: int, st: Dict[str, Any], active_set: set) -> None:
        n_a = len(st["alive"])
        cur_vit = st["vit"].copy()
        cur_team_vit = float(st["team_vit_sum"])
        cur_alive_c = int(st["alive_count"])

        # Initialize baselines at step 0
        if self.step_idx[w] == 0:
            self.prev_team_vit_sum[w] = cur_team_vit
            self.prev_alive_count[w] = cur_alive_c
            self.en_min_vit[w] = np.ones(len(st["en_team_vit"]), dtype=np.float32)

        ally_vit_loss = max(0.0, self.prev_team_vit_sum[w] - cur_team_vit)
        ally_deaths_step = max(0, self.prev_alive_count[w] - cur_alive_c)
        self.prev_team_vit_sum[w] = cur_team_vit
        self.prev_alive_count[w] = cur_alive_c

        if self.first_death_step[w] is None and cur_alive_c < n_a:
            self.first_death_step[w] = int(self.step_idx[w])

        # Monotonic enemy vitality removed (immune to sight leave/re-entry double-counting!)
        en_min = self.en_min_vit[w]
        if en_min is None:
            en_min = np.ones(len(st["en_team_vit"]), dtype=np.float32)
            self.en_min_vit[w] = en_min
        prev_cum_en = self.cum_enemy_vit_removed[w]
        for j in range(len(en_min)):
            if bool(st["en_team_vis"][j]):
                en_min[j] = min(float(en_min[j]), float(st["en_team_vit"][j]))
        cur_cum_en = float(np.sum(1.0 - np.clip(en_min, 0.0, 1.0)))
        en_dmg_step = max(0.0, cur_cum_en - prev_cum_en)
        self.cum_enemy_vit_removed[w] = cur_cum_en

        # Update active/post-handover skill attribution from transition (t-1 -> t)
        prev_set = self.prev_active_skills[w]
        for sid in prev_set:
            ws = self.skill_win_stats[w][sid]
            ws["active_ep_steps"] += 1.0
            ws["window_ally_vit_loss"] += ally_vit_loss
            ws["window_enemy_vit_dmg"] += en_dmg_step
            self.skill_last_spread[w][sid] = float(st["live_spread"])

        for sid in list(self.post8_timers[w].keys()):
            rem = self.post8_timers[w][sid]
            if rem > 0:
                ws = self.skill_win_stats[w][sid]
                ws["post8_ally_vit_loss"] += ally_vit_loss
                ws["post8_enemy_vit_dmg"] += en_dmg_step
                ws["post8_deaths"] += float(ally_deaths_step)
                if rem - 1 <= 0:
                    del self.post8_timers[w][sid]
                else:
                    self.post8_timers[w][sid] = rem - 1

        # Detect skill entries and handovers at step t
        for sid in active_set - prev_set:
            self.skill_entry_spread[w][sid] = float(st["live_spread"])
            self.skill_last_spread[w][sid] = float(st["live_spread"])
            self.skill_win_stats[w][sid]["window_entries"] += 1.0
        for sid in prev_set - active_set:
            ws = self.skill_win_stats[w][sid]
            ws["handovers"] += 1.0
            ent_sp = self.skill_entry_spread[w].get(sid, float(st["live_spread"]))
            ws["spread_reduction_sum"] += ent_sp - float(st["live_spread"])
            self.post8_timers[w][sid] = 8
        self.prev_active_skills[w] = set(active_set)

        # 4-Stage Funnel Checkpoints
        if self.first_contact_step[w] == self.step_idx[w]:
            self.contact_spread[w] = float(st["live_spread"])
            if cur_alive_c >= n_a and (float(st["live_spread"]) <= 5.2 or float(st["max_isolated_dist"]) < 3.6):
                self.reached_F1[w] = True
        if bool(st["sync_volley_ready"]):
            self.sync_volley_steps[w] += 1
            if self.sync_volley_steps[w] >= 2:
                self.reached_F2[w] = True
        if int(st["contact_age"]) >= 8 and cur_alive_c >= max(3, n_a - 1) and cur_cum_en >= 1.35:
            self.reached_F3[w] = True

        self.vit_hist[w].append(cur_vit)

    def plan_step_assignments(
        self,
        w: int,
        obs: np.ndarray,
        avail: np.ndarray,
        *,
        advance_counters: bool = True,
    ) -> Tuple[
        Dict[str, Any],
        np.ndarray,
        List[str],
        List[str],
        List[str],
        np.ndarray,
        List[Tuple[float, float]],
        List[Optional[int]],
        List[Optional[int]],
    ]:
        if self.opening_info[w] is None:
            self.opening_info[w] = opening_info_from_obs(obs, avail, self.race)
            self.opening_cell[w] = str(self.opening_info[w]["cell"])
            self.opening_diameter[w] = float(self.opening_info[w].get("ally_max_Spread", 4.0))

        n_a = int(obs.shape[0])
        if len(self.steps_since_atk[w]) != n_a:
            self.steps_since_atk[w] = np.full(n_a, 4, dtype=np.int32)
            self.last_actions_int[w] = np.zeros(n_a, dtype=np.int64)

        vh = self.vit_hist[w]
        prev_v1 = vh[-1] if len(vh) >= 1 else np.ones(n_a, dtype=np.float32)
        prev_v3 = vh[0] if len(vh) >= 1 else np.ones(n_a, dtype=np.float32)

        st = extract_live_state_v15(
            obs,
            avail,
            step_idx=self.step_idx[w],
            first_contact_step=self.first_contact_step[w],
            opening_cell=self.opening_cell[w],
            opening_diameter=self.opening_diameter[w],
            steps_since_atk=self.steps_since_atk[w],
            prev_vit_1=prev_v1,
            prev_vit_3=prev_v3,
            last_actions=self.last_actions_int[w],
            race=self.race,
        )
        urgent_contact = False
        if st["enemy_visible"] and self.first_contact_step[w] is None:
            if advance_counters:
                self.first_contact_step[w] = self.step_idx[w]
                urgent_contact = True
            st = extract_live_state_v15(
                obs,
                avail,
                step_idx=self.step_idx[w],
                first_contact_step=(self.step_idx[w] if not advance_counters else self.first_contact_step[w]),
                opening_cell=self.opening_cell[w],
                opening_diameter=self.opening_diameter[w],
                steps_since_atk=self.steps_since_atk[w],
                prev_vit_1=prev_v1,
                prev_vit_3=prev_v3,
                last_actions=self.last_actions_int[w],
                race=self.race,
            )

        rhythm = compute_public_trunk_rhythm_v15(st)

        matched_idx: Optional[int] = None
        matched_pr_id: Optional[int] = None
        for r_i, rule in enumerate(self.rules):
            used = int(self.rule_steps[w][rule["rule_id"]])
            ok, pr_id = rule_matches_live_state_v15(rule["when"], st, rule_steps_used=used)
            if ok:
                matched_idx = r_i
                matched_pr_id = pr_id
                break

        urgent_peel = matched_idx is not None and str(self.rules[matched_idx]["when"].get("pressured_mode", "none")) != "none"
        cur_idx = self.cur_rule_idx[w]
        if cur_idx is not None and self.dwell_steps[w] < self.min_dwell and (not urgent_contact) and (not urgent_peel):
            cur_rule = self.rules[cur_idx]
            cur_used = int(self.rule_steps[w][cur_rule["rule_id"]])
            cur_ok, cur_pr = rule_matches_live_state_v15(cur_rule["when"], st, rule_steps_used=cur_used)
            if cur_ok:
                matched_idx = cur_idx
                matched_pr_id = cur_pr

        if matched_idx is not None:
            rule = self.rules[matched_idx]
            skill_ids, roles, goal_modes, protectees = resolve_group_assignments_v15(rule, self.fallback, st, matched_pr_id)
        else:
            skill_ids = [str(self.fallback["skill_id"])] * n_a
            roles = [str(self.fallback["role"])] * n_a
            goal_modes = [str(self.fallback["goal_mode"])] * n_a
            protectees = [None] * n_a

        g_vec = np.zeros((n_a, GOAL_DIM_V15), dtype=np.float32)
        anchor_vecs: List[Tuple[float, float]] = [(0.0, 0.0)] * n_a
        best_vis: List[Optional[int]] = [None] * n_a
        best_atk: List[Optional[int]] = [None] * n_a
        for ag in range(n_a):
            gv, av_xy, bv, ba = compute_skill_goal_vec_v15(ag, avail[ag], goal_modes[ag], st, protectee_id=protectees[ag])
            g_vec[ag] = gv
            anchor_vecs[ag] = av_xy
            best_vis[ag] = bv
            best_atk[ag] = ba

        if advance_counters:
            if matched_idx == cur_idx:
                self.dwell_steps[w] += 1
            else:
                self.cur_rule_idx[w] = matched_idx
                self.dwell_steps[w] = 1

            if matched_idx is not None:
                self.rule_steps[w][self.rules[matched_idx]["rule_id"]] += 1
            else:
                self.rule_steps[w]["_fallback"] += 1

            alive = st["alive"]
            active_set = set()
            prev_sk = self.prev_agent_skills[w]
            for i in range(n_a):
                if not bool(alive[i]):
                    continue
                sid = skill_ids[i]
                active_set.add(sid)
                self.skill_steps[w][sid] += 1
                self.phase_skill_steps[w][st["phase"]][sid] += 1
                self.total_alive_agent_steps[w] += 1
                if prev_sk is None or prev_sk[i] != sid:
                    self.skill_invocations[w][sid] += 1
            self.prev_agent_skills[w] = list(skill_ids)
            if len(active_set) >= 2:
                self.parallel_group_steps[w] += 1
            self.total_episode_steps[w] += 1

            self._update_funnel_and_window_telemetry(w, st, active_set)

            if self.record_step_digest and len(self.step_digests[w]) < 120:
                r_ev, r_ed = (
                    (round(float(st["pressured_ranged_cands"][0][1]), 3), round(float(st["pressured_ranged_cands"][0][2]), 3))
                    if st["pressured_ranged_cands"]
                    else (2.0, 2.0)
                )
                a_ev, a_ed = (
                    (round(float(st["pressured_any_cands"][0][0]), 3), round(float(st["pressured_any_cands"][0][1]), 3))
                    if st["pressured_any_cands"]
                    else (2.0, 2.0)
                )
                self.step_digests[w].append(
                    dict(
                        cell=st["opening_cell"],
                        ph=st["phase"],
                        sp=round(float(st["live_spread"]), 2),
                        ac=int(st["alive_count"]),
                        iso=bool(st["isolated_ally_id"] is not None),
                        sv=bool(st["sync_volley_ready"]),
                        spl=bool(st["enemy_splash_visible"] or float(st["min_ally_spacing"]) < 1.95),
                        lhp=bool(st["low_hp_enemy_visible"]),
                        r_ev=r_ev,
                        r_ed=r_ed,
                        a_ev=a_ev,
                        a_ed=a_ed,
                        sk=sorted(active_set),
                    )
                )

        return st, rhythm, skill_ids, roles, goal_modes, g_vec, anchor_vecs, best_vis, best_atk

    def record_executed_actions(self, w: int, row: np.ndarray) -> None:
        self.last_actions_int[w] = row.copy()
        fired = row >= 6
        self.steps_since_atk[w] = np.where(fired, 0, self.steps_since_atk[w] + 1)
        self.act_hashers[w].update(row.astype(np.int64).tobytes())
        self.step_idx[w] += 1

    @torch.no_grad()
    def act(
        self,
        obs_batch: np.ndarray,
        avail_batch: np.ndarray,
        env_indices: Sequence[int],
        deterministic: bool = True,
    ) -> np.ndarray:
        wids = [int(w) for w in env_indices]
        self._ensure_buffers(int(obs_batch.shape[-2]), int(avail_batch.shape[-1]))
        assert self.last_act is not None

        K = len(wids)
        n_a = self.n_agents
        acts_out = np.zeros((K, n_a), dtype=np.int64)

        plans = []
        any_neural = False
        for b_i, w in enumerate(wids):
            pl = self.plan_step_assignments(w, obs_batch[b_i], avail_batch[b_i], advance_counters=True)
            plans.append(pl)
            if any(sid in self.skill_to_slot for sid in pl[2]):
                any_neural = True

        neural_acts = None
        if self.policy is not None and self.h_a is not None and any_neural:
            rh_np = np.zeros((K, n_a, TRUNK_RHYTHM_DIM_V15), dtype=np.float32)
            z_np = np.zeros((K, n_a), dtype=np.int64)
            r_np = np.zeros((K, n_a), dtype=np.int64)
            g_np = np.zeros((K, n_a, GOAL_DIM_V15), dtype=np.float32)
            for b_i, (_st, rh, sids, roles, _gms, g_vec, *_rest) in enumerate(plans):
                rh_np[b_i] = rh
                for ag in range(n_a):
                    z_np[b_i, ag] = int(self.skill_to_slot.get(sids[ag], 0))
                    r_np[b_i, ag] = int(ROLE_TO_ID_V15.get(roles[ag], 0))
                g_np[b_i] = g_vec

            ot = torch.as_tensor(obs_batch, dtype=torch.float32, device=self.device).reshape(K * n_a, -1)
            avt = torch.as_tensor(avail_batch, dtype=torch.float32, device=self.device).reshape(K * n_a, self.n_actions)
            lat = torch.stack([self.last_act[w] for w in wids], dim=0).reshape(K * n_a, self.n_actions)
            rht = torch.as_tensor(rh_np, dtype=torch.float32, device=self.device).reshape(K * n_a, TRUNK_RHYTHM_DIM_V15)
            zt = torch.as_tensor(z_np, dtype=torch.long, device=self.device).reshape(K * n_a)
            rt = torch.as_tensor(r_np, dtype=torch.long, device=self.device).reshape(K * n_a)
            gt = torch.as_tensor(g_np, dtype=torch.float32, device=self.device).reshape(K * n_a, GOAL_DIM_V15)
            ht = torch.stack([self.h_a[:, w] for w in wids], dim=1).reshape(1, K * n_a, -1)

            a_t, _, _, hn_t, _ = self.policy.act_step(ot, avt, lat, rht, zt, rt, gt, ht, deterministic=deterministic)
            neural_acts = a_t.reshape(K, n_a).detach().cpu().numpy().astype(np.int64)
            hn_3d = hn_t.reshape(1, K, n_a, -1)
            for b_i, w in enumerate(wids):
                self.h_a[:, w] = hn_3d[:, b_i]

        for b_i, w in enumerate(wids):
            st, _rh, sids, _roles, _gms, _g, anchor_vecs, best_vis, best_atk = plans[b_i]
            av = avail_batch[b_i]
            row = np.zeros(n_a, dtype=np.int64)
            for ag in range(n_a):
                sid = sids[ag]
                if sid in self.skill_to_slot and neural_acts is not None:
                    act_i = int(neural_acts[b_i, ag])
                else:
                    act_i = act_k0_primitive_v15(sid, ag, av[ag], anchor_vecs[ag], best_vis[ag], best_atk[ag], st)
                if av[ag, act_i] < 0.5:
                    act_i = int(np.argmax(av[ag]))
                row[ag] = act_i
            acts_out[b_i] = row
            self.last_act[w] = F.one_hot(
                torch.as_tensor(row, dtype=torch.long, device=self.device), num_classes=self.n_actions
            ).float()
            self.record_executed_actions(w, row)

        return acts_out

    def get_env_telemetry(self, env_idx: int) -> Dict[str, Any]:
        w = int(env_idx)
        tot_ag = max(1, self.total_alive_agent_steps[w])
        tot_ep = max(1, self.total_episode_steps[w])

        win_out: Dict[str, Dict[str, float]] = {}
        for sid, ws in self.skill_win_stats[w].items():
            d = dict(ws)
            if sid in self.prev_active_skills[w]:
                ent_sp = self.skill_entry_spread[w].get(sid, 0.0)
                lst_sp = self.skill_last_spread[w].get(sid, ent_sp)
                d["spread_reduction_sum"] = float(d.get("spread_reduction_sum", 0.0)) + (ent_sp - lst_sp)
            d["window_trade_delta"] = round(float(d.get("window_enemy_vit_dmg", 0.0) - d.get("window_ally_vit_loss", 0.0)), 4)
            win_out[sid] = {k: round(float(v), 4) for k, v in d.items()}

        return dict(
            plan_name=self.program["plan_name"],
            opening_cell=self.opening_cell[w],
            total_alive_agent_steps=int(self.total_alive_agent_steps[w]),
            total_episode_steps=int(self.total_episode_steps[w]),
            skill_step_counts=dict(self.skill_steps[w]),
            skill_step_shares={k: round(v / tot_ag, 4) for k, v in self.skill_steps[w].items()},
            skill_invocation_counts=dict(self.skill_invocations[w]),
            rule_step_counts=dict(self.rule_steps[w]),
            phase_skill_steps={ph: dict(cnt) for ph, cnt in self.phase_skill_steps[w].items()},
            parallel_group_steps=int(self.parallel_group_steps[w]),
            parallel_group_rate=round(self.parallel_group_steps[w] / tot_ep, 4),
            backbone_agent_steps=0,
            funnel=dict(
                first_contact_step=self.first_contact_step[w],
                contact_spread=(round(float(self.contact_spread[w]), 3) if self.contact_spread[w] is not None else None),
                first_death_step=self.first_death_step[w],
                cum_enemy_vit_removed=round(float(self.cum_enemy_vit_removed[w]), 4),
                sync_volley_steps=int(self.sync_volley_steps[w]),
                reached_F1_cohesive_contact=bool(self.reached_F1[w]),
                reached_F2_sync_volley=bool(self.reached_F2[w]),
                reached_F3_mid_positive_trade=bool(self.reached_F3[w]),
            ),
            skill_windows=win_out,
            public_step_digest=self.step_digests[w],
            actions_sha256=self.act_hashers[w].hexdigest()[:16],
        )
