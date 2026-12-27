"""BiCoSkill V9 Multi-Group Parallel, Repeatable, Dynamic-Switching Tactical Scheduler.

Eliminates ALL V7.1 upper-planning bottlenecks AND removes the monolithic combat backbone completely:
  1. ZERO monolithic combat backbone: 100.0% of alive agent-steps are governed by an explicit skill
     in the current library `K` (`prim_*` atomic primitives or `sk_*` learned neural skills).
  2. TRUE multi-group parallel execution: on EVERY step `t`, distinct disjoint subgroups of alive agents
     simultaneously execute DIFFERENT skills/roles/goals (e.g., `pressured_ranged -> sk_peel_cover`,
     `nearest_melee_to_pressured -> sk_frontline_screen`, `all_ranged -> sk_antisplash_spread`).
  3. REPEATABLE dynamic invocation: NO one-shot `used_skill_ids` limit! Skills dynamically switch,
     yield, and RE-TRIGGER whenever observable tactical regimes reoccur (with hysteresis `min_dwell_steps`
     and immediate urgent override on first enemy contact or pressured ranged unit!).
  4. Unified recurrent hidden state `h_a` across `SkillConditionedEntityPolicyV9` so dynamic skill
     handovers NEVER suffer cold-GRU collapse!
"""
from __future__ import annotations

import hashlib
from collections import Counter, defaultdict
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np
import torch
import torch.nn.functional as F

from paper_coev.coev_v61.contracts_v61 import CELLS, opening_info_from_obs
from paper_coev.coev_v9.primitives_v9 import (
    GOAL_MODES_V9,
    PRIMITIVE_SKILLS_V9,
    ROLE_TO_ID_V9,
    ROLES_V9,
    act_primitive_agent_v9,
    compute_agent_goal_features_v9,
    extract_live_team_state_v9,
)

PHASES_V9: Tuple[str, ...] = (
    "any",
    "pre_contact",
    "first_contact",
    "mid_battle",
    "endgame_low_count",
)

GROUP_SELECTORS_V9: Tuple[str, ...] = (
    "pressured_ranged",
    "nearest_melee_to_pressured",
    "nearest_ally_to_pressured",
    "isolated_ally",
    "nearest_ally_to_isolated",
    "all_melee",
    "all_ranged",
    "colossus_only",
    "low_hp_allies",
    "high_hp_allies",
    "idle_or_out_of_range",
    "remaining_allies",
)


def tactical_program_v9_schema(available_skill_ids: Sequence[str]) -> Dict[str, Any]:
    """Strict JSON Schema for BiCoSkill V9 multi-group repeatable `TacticalProgramV9` proposals."""
    sk_enum = sorted(set(str(s) for s in available_skill_ids))
    assign_item = {
        "type": "object",
        "properties": {
            "group": {"type": "string", "enum": list(GROUP_SELECTORS_V9)},
            "skill_id": {"type": "string", "enum": sk_enum},
            "role": {"type": "string", "enum": list(ROLES_V9)},
            "goal_mode": {"type": "string", "enum": list(GOAL_MODES_V9)},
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
                    "phase": {"type": "string", "enum": list(PHASES_V9)},
                    "min_live_spread": {"type": "number", "minimum": 0.0, "maximum": 35.0},
                    "max_live_spread": {"type": "number", "minimum": 0.0, "maximum": 40.0},
                    "require_pressured_ranged": {"type": "boolean"},
                    "hp_thresh": {"type": "number", "minimum": 0.30, "maximum": 0.85},
                    "threat_dist": {"type": "number", "minimum": 0.30, "maximum": 0.85},
                    "require_enemy_splash_or_clump": {"type": "boolean"},
                    "require_low_hp_enemy": {"type": "boolean"},
                    "require_isolated_ally": {"type": "boolean"},
                    "min_alive_allies": {"type": "integer", "minimum": 1, "maximum": 6},
                    "max_alive_allies": {"type": "integer", "minimum": 1, "maximum": 6},
                },
                "required": [
                    "opening_cells",
                    "phase",
                    "min_live_spread",
                    "max_live_spread",
                    "require_pressured_ranged",
                    "hp_thresh",
                    "threat_dist",
                    "require_enemy_splash_or_clump",
                    "require_low_hp_enemy",
                    "require_isolated_ally",
                    "min_alive_allies",
                    "max_alive_allies",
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
                    "role": {"type": "string", "enum": list(ROLES_V9)},
                    "goal_mode": {"type": "string", "enum": list(GOAL_MODES_V9)},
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


def make_when_v9(
    *,
    opening_cells: Sequence[str] = CELLS,
    phase: str = "any",
    min_live_spread: float = 0.0,
    max_live_spread: float = 40.0,
    require_pressured_ranged: bool = False,
    hp_thresh: float = 0.65,
    threat_dist: float = 0.58,
    require_enemy_splash_or_clump: bool = False,
    require_low_hp_enemy: bool = False,
    require_isolated_ally: bool = False,
    min_alive_allies: int = 1,
    max_alive_allies: int = 6,
) -> Dict[str, Any]:
    return dict(
        opening_cells=list(opening_cells),
        phase=phase,
        min_live_spread=float(min_live_spread),
        max_live_spread=float(max_live_spread),
        require_pressured_ranged=bool(require_pressured_ranged),
        hp_thresh=float(hp_thresh),
        threat_dist=float(threat_dist),
        require_enemy_splash_or_clump=bool(require_enemy_splash_or_clump),
        require_low_hp_enemy=bool(require_low_hp_enemy),
        require_isolated_ally=bool(require_isolated_ally),
        min_alive_allies=int(min_alive_allies),
        max_alive_allies=int(max_alive_allies),
    )


def sanitize_program_v9(program: Dict[str, Any]) -> Dict[str, Any]:
    import json

    p = json.loads(json.dumps(program))
    p["min_dwell_steps"] = int(np.clip(int(p.get("min_dwell_steps", 3)), 1, 8))
    for r in p["tactical_rules"]:
        w = r["when"]
        if w["min_live_spread"] > w["max_live_spread"]:
            w["min_live_spread"], w["max_live_spread"] = w["max_live_spread"], w["min_live_spread"]
        if w["min_alive_allies"] > w["max_alive_allies"]:
            w["min_alive_allies"], w["max_alive_allies"] = w["max_alive_allies"], w["min_alive_allies"]
    return p


def default_primitive_program_v9() -> Dict[str, Any]:
    """Balanced multi-phase, multi-group tactical program over ONLY the 6 local-obs primitives (0 RL)."""
    return dict(
        plan_name="prim_default_multi_group",
        rationale="Multi-phase primitive baseline: regroup dispersed opening, frontline screen + ranged focus, peel+cover pressured ranged.",
        min_dwell_steps=3,
        default_fallback=dict(skill_id="prim_focus_fire", role="primary", goal_mode="weakest_enemy"),
        tactical_rules=[
            dict(
                rule_id="r_pre_regroup",
                when=make_when_v9(phase="pre_contact", min_live_spread=5.5),
                assignments=[dict(group="remaining_allies", skill_id="prim_regroup_centroid", role="regroup", goal_mode="ranged_anchor")],
            ),
            dict(
                rule_id="r_pre_advance",
                when=make_when_v9(phase="pre_contact"),
                assignments=[
                    dict(group="all_melee", skill_id="prim_frontline_screen", role="frontline", goal_mode="frontline_intercept"),
                    dict(group="remaining_allies", skill_id="prim_search_advance", role="ranged_dps", goal_mode="weakest_enemy"),
                ],
            ),
            dict(
                rule_id="r_peel_cover",
                when=make_when_v9(require_pressured_ranged=True, hp_thresh=0.58, threat_dist=0.55),
                assignments=[
                    dict(group="pressured_ranged", skill_id="prim_peel_retreat", role="peel", goal_mode="safe_retreat_vec"),
                    dict(group="nearest_melee_to_pressured", skill_id="prim_frontline_screen", role="support", goal_mode="closest_threat"),
                    dict(group="remaining_allies", skill_id="prim_focus_fire", role="ranged_dps", goal_mode="weakest_enemy"),
                ],
            ),
            dict(
                rule_id="r_antisplash_kite",
                when=make_when_v9(require_enemy_splash_or_clump=True),
                assignments=[
                    dict(group="all_melee", skill_id="prim_frontline_screen", role="frontline", goal_mode="enemy_splash_threat"),
                    dict(group="all_ranged", skill_id="prim_kite_cooldown", role="ranged_dps", goal_mode="flank_spread"),
                ],
            ),
            dict(
                rule_id="r_combat_split",
                when=make_when_v9(phase="any"),
                assignments=[
                    dict(group="all_melee", skill_id="prim_frontline_screen", role="frontline", goal_mode="frontline_intercept"),
                    dict(group="all_ranged", skill_id="prim_kite_cooldown", role="ranged_dps", goal_mode="weakest_enemy"),
                ],
            ),
        ],
    )


def pure_focus_primitive_program_v9() -> Dict[str, Any]:
    """Minimal single-skill floor: every agent executes `prim_focus_fire` (0 RL, no composition)."""
    return dict(
        plan_name="prim_single_focus_floor",
        rationale="Minimal single-primitive floor with zero tactical decomposition.",
        min_dwell_steps=3,
        default_fallback=dict(skill_id="prim_focus_fire", role="primary", goal_mode="weakest_enemy"),
        tactical_rules=[
            dict(
                rule_id="r_all_focus",
                when=make_when_v9(phase="any"),
                assignments=[dict(group="remaining_allies", skill_id="prim_focus_fire", role="primary", goal_mode="weakest_enemy")],
            )
        ],
    )


def atomic_micro_train_program_v9() -> Dict[str, Any]:
    """Stage 1A training program using ONLY the 4 single-agent atomic skills (100% of alive agents train!)."""
    return dict(
        plan_name="s1a_atomic_micro_4skills",
        rationale="Stage 1A atomic micro training covering sk_regroup_form, sk_focus_fire, sk_kite_cooldown, sk_antisplash_spread.",
        min_dwell_steps=3,
        default_fallback=dict(skill_id="sk_focus_fire", role="primary", goal_mode="weakest_enemy"),
        tactical_rules=[
            dict(
                rule_id="r_pre_regroup",
                when=make_when_v9(phase="pre_contact", min_live_spread=5.5),
                assignments=[dict(group="remaining_allies", skill_id="sk_regroup_form", role="regroup", goal_mode="ranged_anchor")],
            ),
            dict(
                rule_id="r_pre_advance",
                when=make_when_v9(phase="pre_contact"),
                assignments=[dict(group="remaining_allies", skill_id="sk_focus_fire", role="primary", goal_mode="frontline_intercept")],
            ),
            dict(
                rule_id="r_antisplash",
                when=make_when_v9(require_enemy_splash_or_clump=True),
                assignments=[
                    dict(group="all_ranged", skill_id="sk_antisplash_spread", role="ranged_dps", goal_mode="flank_spread"),
                    dict(group="remaining_allies", skill_id="sk_focus_fire", role="frontline", goal_mode="enemy_splash_threat"),
                ],
            ),
            dict(
                rule_id="r_combat_atomic",
                when=make_when_v9(phase="any"),
                assignments=[
                    dict(group="all_ranged", skill_id="sk_kite_cooldown", role="ranged_dps", goal_mode="weakest_enemy"),
                    dict(group="remaining_allies", skill_id="sk_focus_fire", role="frontline", goal_mode="weakest_enemy"),
                ],
            ),
        ],
    )


def default_neural_kbase_program_v9() -> Dict[str, Any]:
    """Foundational multi-group repeatable tactical program over the 6 learned `K_base` neural skills (ZERO backbone!)."""
    return dict(
        plan_name="kbase_multi_group_default",
        rationale="100% skill-composed multi-group program across all 6 foundational learned neural skills.",
        min_dwell_steps=3,
        default_fallback=dict(skill_id="sk_focus_fire", role="primary", goal_mode="weakest_enemy"),
        tactical_rules=[
            dict(
                rule_id="r_pre_regroup",
                when=make_when_v9(phase="pre_contact", min_live_spread=5.5),
                assignments=[dict(group="remaining_allies", skill_id="sk_regroup_form", role="regroup", goal_mode="ranged_anchor")],
            ),
            dict(
                rule_id="r_pre_advance",
                when=make_when_v9(phase="pre_contact"),
                assignments=[
                    dict(group="all_melee", skill_id="sk_frontline_screen", role="frontline", goal_mode="frontline_intercept"),
                    dict(group="remaining_allies", skill_id="sk_focus_fire", role="ranged_dps", goal_mode="frontline_intercept"),
                ],
            ),
            dict(
                rule_id="r_peel_cover",
                when=make_when_v9(require_pressured_ranged=True, hp_thresh=0.60, threat_dist=0.55),
                assignments=[
                    dict(group="pressured_ranged", skill_id="sk_peel_cover", role="peel", goal_mode="safe_retreat_vec"),
                    dict(group="nearest_melee_to_pressured", skill_id="sk_frontline_screen", role="support", goal_mode="closest_threat"),
                    dict(group="remaining_allies", skill_id="sk_focus_fire", role="ranged_dps", goal_mode="weakest_enemy"),
                ],
            ),
            dict(
                rule_id="r_antisplash",
                when=make_when_v9(require_enemy_splash_or_clump=True),
                assignments=[
                    dict(group="all_melee", skill_id="sk_frontline_screen", role="frontline", goal_mode="enemy_splash_threat"),
                    dict(group="all_ranged", skill_id="sk_antisplash_spread", role="ranged_dps", goal_mode="flank_spread"),
                ],
            ),
            dict(
                rule_id="r_mid_combat_split",
                when=make_when_v9(phase="any"),
                assignments=[
                    dict(group="all_melee", skill_id="sk_frontline_screen", role="frontline", goal_mode="frontline_intercept"),
                    dict(group="all_ranged", skill_id="sk_kite_cooldown", role="ranged_dps", goal_mode="weakest_enemy"),
                ],
            ),
        ],
    )


def _find_pressured_ranged_id(st: Dict[str, Any], hp_thresh: float, threat_dist: float) -> Optional[int]:
    for _prio, vit_i, nd_i, idx in st["pressured_ranged_cands"]:
        if vit_i <= hp_thresh and nd_i <= threat_dist:
            return int(idx)
    return None


def rule_matches_live_state_v9(when: Dict[str, Any], st: Dict[str, Any]) -> Tuple[bool, Optional[int]]:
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
    if bool(when["require_enemy_splash_or_clump"]):
        if not (bool(st["enemy_splash_visible"]) or float(st["min_ally_spacing"]) < 1.90):
            return False, None
    if bool(when["require_low_hp_enemy"]) and not bool(st["low_hp_enemy_visible"]):
        return False, None
    if bool(when["require_isolated_ally"]) and st["isolated_ally_id"] is None:
        return False, None
    pr_id = _find_pressured_ranged_id(st, float(when["hp_thresh"]), float(when["threat_dist"]))
    if bool(when["require_pressured_ranged"]) and pr_id is None:
        return False, None
    return True, pr_id


def resolve_group_assignments_v9(
    rule: Dict[str, Any],
    fallback: Dict[str, Any],
    st: Dict[str, Any],
    pressured_id: Optional[int],
) -> Tuple[List[str], List[str], List[str]]:
    """Assign EVERY agent `0..n-1` to a disjoint `(skill_id, role, goal_mode)` tuple (100% alive coverage!)."""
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
    assigned = np.zeros(n, dtype=bool)

    def _pick_nearest(anchor_id: Optional[int], melee_only: bool) -> List[int]:
        if anchor_id is None or not bool(alive[anchor_id]):
            return []
        pool = [
            i
            for i in range(n)
            if bool(alive[i]) and (not assigned[i]) and i != anchor_id and ((not melee_only) or int(utypes[i]) == 1)
        ]
        if not pool:
            return []
        pool.sort(key=lambda idx: (round(float(np.linalg.norm(xy[idx] - xy[anchor_id])), 5), -round(float(vit[idx]), 5), idx))
        return [pool[0]]

    for a in rule["assignments"]:
        grp = str(a["group"])
        chosen: List[int] = []
        if grp == "pressured_ranged":
            if pressured_id is not None and bool(alive[pressured_id]) and not assigned[pressured_id]:
                chosen = [pressured_id]
        elif grp == "nearest_melee_to_pressured":
            chosen = _pick_nearest(pressured_id, melee_only=True)
        elif grp == "nearest_ally_to_pressured":
            chosen = _pick_nearest(pressured_id, melee_only=False)
        elif grp == "isolated_ally":
            if iso_id is not None and bool(alive[iso_id]) and not assigned[iso_id]:
                chosen = [iso_id]
        elif grp == "nearest_ally_to_isolated":
            chosen = _pick_nearest(iso_id, melee_only=False)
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
        elif grp == "idle_or_out_of_range":
            chosen = [i for i in range(n) if bool(alive[i]) and (not assigned[i]) and (not bool(can_atk[i]))]
        elif grp == "remaining_allies":
            chosen = [i for i in range(n) if bool(alive[i]) and (not assigned[i])]

        for idx in chosen:
            if assigned[idx]:
                raise RuntimeError(f"Overlapping group assignment for agent {idx}")
            assigned[idx] = True
            skill_ids[idx] = str(a["skill_id"])
            roles[idx] = str(a["role"])
            goal_modes[idx] = str(a["goal_mode"])

    return skill_ids, roles, goal_modes


class TeamSkillSchedulerV9:
    """Multi-group parallel, repeatable, 100%-skill-composed scheduler (`LedgerEnv` & `6v6` compatible!)."""

    def __init__(
        self,
        program: Dict[str, Any],
        skill_to_slot: Dict[str, int],
        neural_policy: Optional[torch.nn.Module],
        n_envs: int,
        device: torch.device,
        *,
        race: str = "protoss",
    ):
        self.program = sanitize_program_v9(program)
        self.skill_to_slot = dict(skill_to_slot)  # maps neural `sk_*` -> int slot `0..15`
        self.policy = neural_policy.eval() if neural_policy is not None else None
        self.n_envs = int(n_envs)
        self.device = device
        self.race = race
        self.min_dwell = int(self.program["min_dwell_steps"])
        self.overlays = [r for r in self.program["tactical_rules"] if r.get("overlay")]
        self.rules = [r for r in self.program["tactical_rules"] if not r.get("overlay")]
        self.fallback = self.program["default_fallback"]

        # Validate every referenced skill exists in primitives or neural skill_to_slot!
        valid = set(PRIMITIVE_SKILLS_V9) | set(self.skill_to_slot.keys())
        if self.fallback["skill_id"] not in valid:
            raise KeyError(f"Unknown fallback skill_id: {self.fallback['skill_id']}")
        for r in self.rules + self.overlays:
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
        self.opening_info: List[Optional[Dict[str, Any]]] = [None] * self.n_envs
        self.last_enemy_dir: List[Optional[np.ndarray]] = [None] * self.n_envs
        self.cur_rule_idx: List[Optional[int]] = [None] * self.n_envs
        self.dwell_steps: List[int] = [0] * self.n_envs
        self.prev_agent_skills: List[Optional[List[str]]] = [None] * self.n_envs

        # Telemetry per worker
        self.skill_steps: List[Counter] = [Counter() for _ in range(self.n_envs)]
        self.skill_invocations: List[Counter] = [Counter() for _ in range(self.n_envs)]
        self.rule_steps: List[Counter] = [Counter() for _ in range(self.n_envs)]
        self.phase_skill_steps: List[Dict[str, Counter]] = [defaultdict(Counter) for _ in range(self.n_envs)]
        self.parallel_group_steps: List[int] = [0] * self.n_envs
        self.total_alive_agent_steps: List[int] = [0] * self.n_envs
        self.total_episode_steps: List[int] = [0] * self.n_envs
        self.act_hashers: List[Any] = [hashlib.sha256() for _ in range(self.n_envs)]
        self.last_telemetry: List[Dict[str, Any]] = [{} for _ in range(self.n_envs)]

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
        if obs is not None and avail is not None:
            self._ensure_buffers(int(obs.shape[0]), int(avail.shape[1]))
        if self.last_act is not None:
            self.last_act[w].zero_()
        if self.h_a is not None:
            self.h_a[:, w].zero_()
        self.step_idx[w] = 0
        self.first_contact_step[w] = None
        self.opening_info[w] = opening_info_from_obs(obs, avail, self.race) if (obs is not None and avail is not None) else None
        self.opening_cell[w] = str(self.opening_info[w]["cell"]) if self.opening_info[w] is not None else "compact_balanced"
        self.last_enemy_dir[w] = None
        self.cur_rule_idx[w] = None
        self.dwell_steps[w] = 0
        self.prev_agent_skills[w] = None
        self.skill_steps[w] = Counter()
        self.skill_invocations[w] = Counter()
        self.rule_steps[w] = Counter()
        self.phase_skill_steps[w] = defaultdict(Counter)
        self.parallel_group_steps[w] = 0
        self.total_alive_agent_steps[w] = 0
        self.total_episode_steps[w] = 0
        self.act_hashers[w] = hashlib.sha256()
        self.last_telemetry[w] = {}

    def reset_envs(self, env_indices: Sequence[int], obs_batch: np.ndarray, avail_batch: np.ndarray) -> None:
        for b_i, w in enumerate(env_indices):
            self.reset_env(int(w), obs=obs_batch[b_i], avail=avail_batch[b_i])

    def plan_step_assignments(
        self, w: int, obs: np.ndarray, avail: np.ndarray
    ) -> Tuple[Dict[str, Any], List[str], List[str], List[str], np.ndarray, List[Tuple[float, float]], List[Optional[int]], List[Optional[int]]]:
        """Compute live state, select repeatable multi-group tactical rule, and build `(z, r, g)` per agent."""
        if self.opening_info[w] is None:
            self.opening_info[w] = opening_info_from_obs(obs, avail, self.race)
            self.opening_cell[w] = str(self.opening_info[w]["cell"])

        st = extract_live_team_state_v9(
            obs,
            avail,
            step_idx=self.step_idx[w],
            first_contact_step=self.first_contact_step[w],
            opening_cell=self.opening_cell[w],
            race=self.race,
        )
        urgent_contact = False
        if st["enemy_visible"]:
            if self.first_contact_step[w] is None:
                self.first_contact_step[w] = self.step_idx[w]
                urgent_contact = True
                st = extract_live_team_state_v9(
                    obs,
                    avail,
                    step_idx=self.step_idx[w],
                    first_contact_step=self.first_contact_step[w],
                    opening_cell=self.opening_cell[w],
                    race=self.race,
                )
            # Track mean direction to visible enemies for search fallback
            v_mask = st["vis"]
            if np.any(v_mask):
                mx = float(st["rx"][v_mask].mean())
                my = float(st["ry"][v_mask].mean())
                nrm = float(np.hypot(mx, my))
                if nrm > 1e-4:
                    self.last_enemy_dir[w] = np.array([mx / nrm, my / nrm], dtype=np.float32)

        # Find highest-priority matching rule
        matched_idx: Optional[int] = None
        matched_pr_id: Optional[int] = None
        for r_i, rule in enumerate(self.rules):
            ok, pr_id = rule_matches_live_state_v9(rule["when"], st)
            if ok:
                matched_idx = r_i
                matched_pr_id = pr_id
                break

        # Hysteresis dwell check (immediately bypassed on urgent first-contact or pressured_ranged trigger!)
        urgent_peel = matched_idx is not None and bool(self.rules[matched_idx]["when"]["require_pressured_ranged"])
        cur_idx = self.cur_rule_idx[w]
        if cur_idx is not None and self.dwell_steps[w] < self.min_dwell and (not urgent_contact) and (not urgent_peel):
            cur_ok, cur_pr = rule_matches_live_state_v9(self.rules[cur_idx]["when"], st)
            if cur_ok:
                matched_idx = cur_idx
                matched_pr_id = cur_pr

        if matched_idx == cur_idx:
            self.dwell_steps[w] += 1
        else:
            self.cur_rule_idx[w] = matched_idx
            self.dwell_steps[w] = 1

        if matched_idx is not None:
            rule = self.rules[matched_idx]
            self.rule_steps[w][rule["rule_id"]] += 1
            skill_ids, roles, goal_modes = resolve_group_assignments_v9(rule, self.fallback, st, matched_pr_id)
        else:
            self.rule_steps[w]["_fallback"] += 1
            n = int(obs.shape[0])
            skill_ids = [str(self.fallback["skill_id"])] * n
            roles = [str(self.fallback["role"])] * n
            goal_modes = [str(self.fallback["goal_mode"])] * n

        # Targeted skill trials override only the specified groups. Preserve dwell and
        # every uninvolved unit's skills, roles and goals, including empty-target cases.
        for overlay in reversed(self.overlays):
            ok, pr = rule_matches_live_state_v9(overlay["when"], st)
            if not ok:
                continue
            sentinel = dict(self.fallback, skill_id="_inherit")
            first = dict(overlay, assignments=overlay["assignments"][:1])
            if not any(s != "_inherit" for s in resolve_group_assignments_v9(first,sentinel,st,pr)[0]):
                continue
            sub, sr, sg = resolve_group_assignments_v9(overlay,sentinel,st,pr)
            self.rule_steps[w][overlay["rule_id"]] += 1
            for i, sid in enumerate(sub):
                if sid != "_inherit":
                    skill_ids[i], roles[i], goal_modes[i] = sid,sr[i],sg[i]

        # Update repeatable skill invocation & parallel multi-group telemetry
        alive = st["alive"]
        active_set = set()
        prev_sk = self.prev_agent_skills[w]
        for i in range(len(alive)):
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

        g_vec, anchor_vecs, best_vis, best_atk = compute_agent_goal_features_v9(
            obs, avail, goal_modes, live_state=st, last_enemy_dir=self.last_enemy_dir[w], race=self.race
        )
        return st, skill_ids, roles, goal_modes, g_vec, anchor_vecs, best_vis, best_atk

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
            pl = self.plan_step_assignments(w, obs_batch[b_i], avail_batch[b_i])
            plans.append(pl)
            if any(sid in self.skill_to_slot for sid in pl[1]):
                any_neural = True

        # Batched forward pass through unified `SkillConditionedEntityPolicyV9` (maintains seamless recurrent `h_a`!)
        neural_acts = None
        if self.policy is not None and self.h_a is not None and any_neural:
            z_np = np.zeros((K, n_a), dtype=np.int64)
            r_np = np.zeros((K, n_a), dtype=np.int64)
            g_np = np.zeros((K, n_a, 12), dtype=np.float32)
            for b_i, (_st, sids, roles, _gms, g_vec, *_rest) in enumerate(plans):
                for ag in range(n_a):
                    z_np[b_i, ag] = int(self.skill_to_slot.get(sids[ag], 0))
                    r_np[b_i, ag] = int(ROLE_TO_ID_V9.get(roles[ag], 0))
                g_np[b_i] = g_vec

            ot = torch.as_tensor(obs_batch, dtype=torch.float32, device=self.device).reshape(K * n_a, -1)
            avt = torch.as_tensor(avail_batch, dtype=torch.float32, device=self.device).reshape(K * n_a, self.n_actions)
            lat = torch.stack([self.last_act[w] for w in wids], dim=0).reshape(K * n_a, self.n_actions)
            zt = torch.as_tensor(z_np, dtype=torch.long, device=self.device).reshape(K * n_a)
            rt = torch.as_tensor(r_np, dtype=torch.long, device=self.device).reshape(K * n_a)
            gt = torch.as_tensor(g_np, dtype=torch.float32, device=self.device).reshape(K * n_a, -1)
            ht = torch.stack([self.h_a[:, w] for w in wids], dim=1).reshape(1, K * n_a, -1)

            a_t, _, _, hn_t, _ = self.policy.act_step(ot, avt, lat, zt, rt, gt, ht, deterministic=deterministic)
            neural_acts = a_t.reshape(K, n_a).detach().cpu().numpy().astype(np.int64)
            hn_3d = hn_t.reshape(1, K, n_a, -1)
            for b_i, w in enumerate(wids):
                self.h_a[:, w] = hn_3d[:, b_i]

        for b_i, w in enumerate(wids):
            st, sids, _roles, _gms, _g, anchor_vecs, best_vis, best_atk = plans[b_i]
            av = avail_batch[b_i]
            row = np.zeros(n_a, dtype=np.int64)
            for ag in range(n_a):
                sid = sids[ag]
                if sid in self.skill_to_slot and neural_acts is not None:
                    act_i = int(neural_acts[b_i, ag])
                else:
                    act_i = act_primitive_agent_v9(sid, ag, av[ag], anchor_vecs[ag], best_vis[ag], best_atk[ag], st)
                if av[ag, act_i] < 0.5:
                    act_i = int(np.argmax(av[ag]))
                row[ag] = act_i
            acts_out[b_i] = row
            self.last_act[w] = F.one_hot(
                torch.as_tensor(row, dtype=torch.long, device=self.device), num_classes=self.n_actions
            ).float()
            self.act_hashers[w].update(row.astype(np.int64).tobytes())
            self.step_idx[w] += 1

        return acts_out

    def on_terminal(self, env_idx: int, obs: np.ndarray, avail: Optional[np.ndarray] = None) -> None:
        self.last_telemetry[int(env_idx)] = self.get_env_telemetry(int(env_idx))

    def get_env_telemetry(self, env_idx: int) -> Dict[str, Any]:
        w = int(env_idx)
        tot_ag = max(1, self.total_alive_agent_steps[w])
        tot_ep = max(1, self.total_episode_steps[w])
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
            backbone_agent_steps=int(self.total_alive_agent_steps[w]-sum(c for s,c in self.skill_steps[w].items() if s in self.skill_to_slot or s in PRIMITIVE_SKILLS_V9)),
            actions_sha256=self.act_hashers[w].hexdigest()[:16],
        )
