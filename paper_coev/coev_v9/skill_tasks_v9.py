"""BiCoSkill V9 Skill Exploration Task Contracts, Deduplicated Archetype Rewards, Diagnostics, & QD Explorer.

Directly incorporates the rich tactical skill space from the user's blueprint & reference skill catalog:
  1. `regroup_and_form`: dispersed allies converge into firing formation (toward centroid / ranged anchor)
  2. `focus_burst`: coordinated target focus on weakest or high-threat (splash/Colossus) enemies
  3. `cooldown_kite_tempo`: weapon-ready fire + cooldown kite movement & re-engagement timing
  4. `antisplash_spread`: spread ranged units to avoid splash damage while maintaining firing line
  5. `frontline_screen_division`: Zealot vs Stalker positional division of labor & opening screen
  6. `peel_and_cover_retreat`: pressured/wounded ranged retreats while nearest ally screens pursuers
  7. `isolated_ally_rescue`: mobilize idle/nearest allies to rendezvous with & protect isolated teammate
  8. `pursuit_and_hold`: finish low-HP retreating enemies while remaining squad holds formation

Strict V7.1 Audit Invariants Preserved:
  - Deduplicated kill tracking: disappearing enemy (`prev_vis=True -> vis=False`) NEVER counts as kill!
  - Strict cross-plan `assert_paired` on every diagnostic and capability card!
  - Provenance-stamped capability cards recording `action_changed_episodes`, `step_share`,
    `mean_invocations_per_ep`, `parallel_group_rate`, and per-cell paired saved/lost!
"""
from __future__ import annotations

import json
from collections import Counter, defaultdict
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np
from jsonschema import Draft202012Validator

from paper_coev.coev_v51.stage2_multirole import per_enemy_visibility_and_vitality
from paper_coev.coev_v52b.stats import compare
from paper_coev.coev_v61.contracts_v61 import CELLS, opening_cell_from_label
from paper_coev.coev_v71.diagnostics_v71 import _check_paired_strict
from paper_coev.coev_v9.primitives_v9 import GOAL_MODES_V9, ROLES_V9
from paper_coev.coev_v9.scheduler_v9 import (
    GROUP_SELECTORS_V9,
    PHASES_V9,
    make_when_v9,
    sanitize_program_v9,
)

ARCHETYPES_V9: Tuple[str, ...] = (
    "regroup_and_form",
    "focus_burst",
    "cooldown_kite_tempo",
    "antisplash_spread",
    "frontline_screen_division",
    "peel_and_cover_retreat",
    "isolated_ally_rescue",
    "pursuit_and_hold",
)

PARTNER_GROUPS_V9: Tuple[str, ...] = (
    "none",
    "nearest_melee_to_pressured",
    "nearest_ally_to_pressured",
    "nearest_ally_to_isolated",
    "all_melee",
    "all_ranged",
    "low_hp_allies",
    "high_hp_allies",
    "remaining_allies",
)


def skill_task_v9_schema(existing_neural_skill_ids: Sequence[str]) -> Dict[str, Any]:
    """Strict JSON Schema for LLM-proposed downward skill exploration tasks (`SkillTaskSpecV9`)."""
    parent_enum = sorted(set(str(s) for s in existing_neural_skill_ids))
    return {
        "type": "object",
        "properties": {
            "skill_name": {"type": "string", "minLength": 3, "maxLength": 38, "pattern": "^[a-z][a-z0-9_]*$"},
            "behavior_archetype": {"type": "string", "enum": list(ARCHETYPES_V9)},
            "parent_skill_id": {"type": "string", "enum": parent_enum},
            "target_cells": {
                "type": "array",
                "minItems": 1,
                "uniqueItems": True,
                "items": {"type": "string", "enum": list(CELLS)},
            },
            "active_phase": {"type": "string", "enum": list(PHASES_V9)},
            "target_group": {"type": "string", "enum": list(GROUP_SELECTORS_V9)},
            "partner_group": {"type": "string", "enum": list(PARTNER_GROUPS_V9)},
            "role": {"type": "string", "enum": list(ROLES_V9)},
            "goal_mode": {"type": "string", "enum": list(GOAL_MODES_V9)},
            "trigger_hints": {
                "type": "object",
                "properties": {
                    "min_live_spread": {"type": "number", "minimum": 0.0, "maximum": 35.0},
                    "max_live_spread": {"type": "number", "minimum": 0.0, "maximum": 40.0},
                    "require_pressured_ranged": {"type": "boolean"},
                    "hp_thresh": {"type": "number", "minimum": 0.35, "maximum": 0.85},
                    "threat_dist": {"type": "number", "minimum": 0.35, "maximum": 0.85},
                    "require_enemy_splash_or_clump": {"type": "boolean"},
                    "require_low_hp_enemy": {"type": "boolean"},
                    "require_isolated_ally": {"type": "boolean"},
                },
                "required": [
                    "min_live_spread",
                    "max_live_spread",
                    "require_pressured_ranged",
                    "hp_thresh",
                    "threat_dist",
                    "require_enemy_splash_or_clump",
                    "require_low_hp_enemy",
                    "require_isolated_ally",
                ],
                "additionalProperties": False,
            },
            "reward_weights": {
                "type": "object",
                "properties": {
                    "w_subgoal_geom": {"type": "number", "minimum": 0.0, "maximum": 1.5},
                    "w_focus_kill": {"type": "number", "minimum": 0.0, "maximum": 1.5},
                    "w_survival_hp": {"type": "number", "minimum": 0.0, "maximum": 1.5},
                    "w_cooldown_tempo": {"type": "number", "minimum": 0.0, "maximum": 1.0},
                },
                "required": ["w_subgoal_geom", "w_focus_kill", "w_survival_hp", "w_cooldown_tempo"],
                "additionalProperties": False,
            },
            "need": {"type": "string", "minLength": 15},
            "expected_tactical_change": {"type": "string", "minLength": 15},
        },
        "required": [
            "skill_name",
            "behavior_archetype",
            "parent_skill_id",
            "target_cells",
            "active_phase",
            "target_group",
            "partner_group",
            "role",
            "goal_mode",
            "trigger_hints",
            "reward_weights",
            "need",
            "expected_tactical_change",
        ],
        "additionalProperties": False,
    }


def validate_skill_task_v9(task: Dict[str, Any], existing_neural_skill_ids: Sequence[str]) -> None:
    Draft202012Validator(skill_task_v9_schema(existing_neural_skill_ids)).validate(task)
    th = task["trigger_hints"]
    if float(th["min_live_spread"]) > float(th["max_live_spread"]):
        raise ValueError("trigger_hints.min_live_spread must be <= max_live_spread")
    if task["active_phase"]=="pre_contact" and any(th[k] for k in ("require_pressured_ranged","require_low_hp_enemy","require_enemy_splash_or_clump")):
        raise ValueError("Pre-contact cannot require enemy visibility")
    tg = str(task["target_group"])
    if "pressured" in tg and not th["require_pressured_ranged"]:
        raise ValueError("A pressure target needs a pressure trigger")
    if "isolated" in tg and not th["require_isolated_ally"]:
        raise ValueError("An isolated target needs its trigger")
    if tg == "remaining_allies" and task["partner_group"]!="none":
        raise ValueError("Partner would always be empty")
    if sum(task["reward_weights"].values())<=0:
        raise ValueError("Missing subgoal reward")
    if tg == "pressured_ranged" and not bool(th["require_pressured_ranged"]):
        raise ValueError("target_group='pressured_ranged' requires trigger_hints.require_pressured_ranged=True")
    if tg == "isolated_ally" and not bool(th["require_isolated_ally"]):
        raise ValueError("target_group='isolated_ally' requires trigger_hints.require_isolated_ally=True")
    if task["partner_group"] in ("nearest_melee_to_pressured", "nearest_ally_to_pressured") and not bool(th["require_pressured_ranged"]):
        raise ValueError("partner_group='*_to_pressured' requires trigger_hints.require_pressured_ranged=True")
    if task["partner_group"] == "nearest_ally_to_isolated" and not bool(th["require_isolated_ally"]):
        raise ValueError("partner_group='nearest_ally_to_isolated' requires trigger_hints.require_isolated_ally=True")
    if task["partner_group"] == tg and tg != "none":
        raise ValueError("partner_group must be distinct from target_group")


def task_to_trial_rule_v9(skill_id: str, task: Dict[str, Any], companion_skill_id: str = "sk_focus_fire") -> Dict[str, Any]:
    """Compile a `SkillTaskSpecV9` into a live multi-group `tactical_rule` to insert into a `TacticalProgramV9`."""
    th = task["trigger_hints"]
    when = make_when_v9(
        opening_cells=task["target_cells"],
        phase=task["active_phase"],
        min_live_spread=th["min_live_spread"],
        max_live_spread=th["max_live_spread"],
        require_pressured_ranged=th["require_pressured_ranged"],
        hp_thresh=th["hp_thresh"],
        threat_dist=th["threat_dist"],
        require_enemy_splash_or_clump=th["require_enemy_splash_or_clump"],
        require_low_hp_enemy=th["require_low_hp_enemy"],
        require_isolated_ally=th["require_isolated_ally"],
    )
    assigns = [
        dict(
            group=str(task["target_group"]),
            skill_id=str(skill_id),
            role=str(task["role"]),
            goal_mode=str(task["goal_mode"]),
        )
    ]
    pg = str(task["partner_group"])
    if pg != "none":
        assigns.append(
            dict(
                group=pg,
                skill_id=str(skill_id),
                role="support",
                goal_mode=("closest_threat" if "pressured" in pg else ("isolated_ally" if "isolated" in pg else str(task["goal_mode"]))),
            )
        )
    return dict(rule_id=f"trial_{skill_id}"[:48], when=when, assignments=assigns, overlay=True)


def insert_trial_rule_into_program_v9(
    base_program: Dict[str, Any],
    skill_id: str,
    task: Dict[str, Any],
    *,
    plan_name: Optional[str] = None,
) -> Dict[str, Any]:
    prog = sanitize_program_v9(base_program)
    prog["plan_name"] = plan_name or f"trial_{skill_id}"[:60]
    comp = str(prog["default_fallback"]["skill_id"])
    rule = task_to_trial_rule_v9(skill_id, task, companion_skill_id=comp)
    # An intervention may not delete or replace any background rule.
    prog["tactical_rules"] = [rule, *prog["tactical_rules"]]
    return prog


class DeduplicatedSubgoalRewardTrackerV9:
    """Bounded per-step archetype subgoal shaping tracker with strict zero-false-kill deduplication."""

    def __init__(self, n_envs: int, race: str = "protoss"):
        self.n_envs = int(n_envs)
        self.race = race
        self.prev_state: List[Optional[Dict[str, Any]]] = [None] * self.n_envs
        self.prev_en_vis: List[Optional[np.ndarray]] = [None] * self.n_envs
        self.prev_en_vit: List[Optional[np.ndarray]] = [None] * self.n_envs
        self.killed_slots: List[set] = [set() for _ in range(self.n_envs)]
        self.unknown_disappears: List[int] = [0] * self.n_envs
        self.confirmed_kills: List[int] = [0] * self.n_envs

    def reset_env(self, w: int, obs: np.ndarray, live_state: Dict[str, Any]) -> None:
        self.prev_state[w] = live_state
        ev, evit = per_enemy_visibility_and_vitality(obs, self.race)
        self.prev_en_vis[w] = ev
        self.prev_en_vit[w] = evit
        self.killed_slots[w] = set()
        # Counts are cumulative for the training receipt. Only reset episode-local slots.

    def compute_step_shaping(
        self,
        w: int,
        next_obs: np.ndarray,
        next_state: Dict[str, Any],
        active_skill_ids: Sequence[str],
        actions_taken: np.ndarray,
        avail_prev: np.ndarray,
        archetype_by_skill: Dict[str, str],
        weights_by_skill: Optional[Dict[str, Dict[str, float]]] = None,
    ) -> np.ndarray:
        """Return bounded per-agent dense subgoal shaping reward `[n_agents]` (STRICTLY deduplicated kills!)."""
        n = len(active_skill_ids)
        out = np.zeros(n, dtype=np.float32)
        prev = self.prev_state[w]
        ev, evit = per_enemy_visibility_and_vitality(next_obs, self.race)
        if prev is None or self.prev_en_vis[w] is None or self.prev_en_vit[w] is None:
            self.reset_env(w, next_obs, next_state)
            return out

        p_ev, p_evit = self.prev_en_vis[w], self.prev_en_vit[w]
        vis_prev_js = [j for j in range(len(p_ev)) if bool(p_ev[j]) and float(p_evit[j]) > 1e-4]
        weakest_j = min(vis_prev_js, key=lambda j: float(p_evit[j])) if vis_prev_js else None

        step_weighted_dmg = 0.0
        step_kills = 0
        for j in range(len(ev)):
            if bool(p_ev[j]) and bool(ev[j]):
                dmg = max(0.0, float(p_evit[j] - evit[j]))
                step_weighted_dmg += dmg * (1.5 if (j == weakest_j or float(p_evit[j]) <= 0.40) else 0.5)
                if (j not in self.killed_slots[w]) and float(p_evit[j]) > 1e-4 and float(evit[j]) <= 1e-4:
                    self.killed_slots[w].add(j)
                    step_kills += 1
                    self.confirmed_kills[w] += 1
            elif bool(p_ev[j]) and (not bool(ev[j])):
                self.unknown_disappears[w] += 1  # Strictly NEVER counted as kill or rewarded!

        # Team geometric deltas
        spread_red = float(np.clip((prev["live_spread"] - next_state["live_spread"]) / 4.0, -0.35, 0.35))
        iso_red = float(np.clip((prev["max_isolated_dist"] - next_state["max_isolated_dist"]) / 4.0, -0.35, 0.35))
        sp_prev = float(prev["min_ally_spacing"])
        sp_next = float(next_state["min_ally_spacing"])
        antisplash_delta = float(np.clip((max(0.0, 2.4 - sp_prev) - max(0.0, 2.4 - sp_next)) * 0.55, -0.30, 0.30))

        p_alive = prev["alive"]
        n_alive = next_state["alive"]
        p_vit = np.where(p_alive, prev["vit"], 0.0)
        n_vit = np.where(n_alive, next_state["vit"], 0.0)
        step_deaths = int((p_alive & (~n_alive)).sum())

        for i in range(n):
            if not bool(p_alive[i]):
                continue
            sid = str(active_skill_ids[i])
            arch = archetype_by_skill.get(sid, "focus_burst")
            rw = (weights_by_skill or {}).get(sid, dict(w_subgoal_geom=0.35, w_focus_kill=0.40, w_survival_hp=0.35, w_cooldown_tempo=0.25))

            vit_loss_i = max(0.0, float(p_vit[i] - n_vit[i]))
            died_i = 1.0 if (bool(p_alive[i]) and not bool(n_alive[i])) else 0.0
            en_sep_i = float(np.clip(next_state["nearest_en_dist"][i] - prev["nearest_en_dist"][i], -0.25, 0.25))
            was_atk_avail = bool(np.any(avail_prev[i, 6:] > 0.5))
            did_attack = int(actions_taken[i]) >= 6
            did_move = int(actions_taken[i]) in (2, 3, 4, 5)

            # Archetype-specific bounded tactical shaping (NO cowardice combat-damage penalty!)
            geom = 0.0
            tempo = 0.0
            if arch == "regroup_and_form":
                geom = spread_red if not bool(prev["enemy_visible"]) else 0.0
            elif arch == "isolated_ally_rescue":
                geom = (0.65 * iso_red + 0.35 * spread_red) if float(prev["max_isolated_dist"]) >= 3.5 else 0.0
            elif arch == "antisplash_spread":
                geom = antisplash_delta if bool(prev["enemy_visible"]) else 0.0
            elif arch == "peel_and_cover_retreat":
                # Only reward retreat when weapon is on cooldown & unit is genuinely low HP!
                if int(prev["utypes"][i]) != 1 and float(p_vit[i]) <= 0.55 and (not was_atk_avail):
                    geom = 0.55 * max(0.0, en_sep_i)
                elif was_atk_avail and did_attack:
                    tempo = 0.15
            elif arch == "frontline_screen_division":
                geom = (-0.45 * en_sep_i if (bool(prev["enemy_visible"]) and float(prev["nearest_en_dist"][i]) > 0.25) else 0.0)
                if was_atk_avail and did_attack:
                    tempo = 0.12
            elif arch == "cooldown_kite_tempo":
                geom = 0.35 * antisplash_delta
                if was_atk_avail and did_attack:
                    tempo = 0.18
                elif (not was_atk_avail) and did_move and en_sep_i > 0.0:
                    tempo = 0.10
            elif arch == "pursuit_and_hold":
                geom = 0.25 if step_kills >= 1 else 0.0
                if was_atk_avail and did_attack:
                    tempo = 0.12
            else:  # focus_burst
                geom = 0.20 * antisplash_delta
                if was_atk_avail and did_attack:
                    tempo = 0.14

            focus_term = float(np.clip(step_weighted_dmg, 0.0, 2.0)) * 0.22 + 0.28 * step_kills
            # Only penalize actual ally deaths mildly; NEVER punish normal combat shield/HP trading!
            surv_pen = 0.25 * died_i

            val = (
                float(rw["w_subgoal_geom"]) * geom
                + float(rw["w_focus_kill"]) * focus_term
                + float(rw["w_cooldown_tempo"]) * tempo
                - float(rw["w_survival_hp"]) * surv_pen
            )
            # Keep shaping strictly bounded (<= 0.08/step) so SMACv2 team outcome always dominates!
            out[i] = float(np.clip(val * 0.10, -0.08, 0.08))

        self.prev_state[w] = next_state
        self.prev_en_vis[w] = ev
        self.prev_en_vit[w] = evit
        return out


def _mean_r(vals: Sequence[float], nd: int = 3) -> float:
    return round(float(np.mean(vals)), nd) if vals else 0.0


def diagnose_tactical_program_v9(
    active_name: str,
    active_eval: Dict[str, Any],
    library_evals: Dict[str, Dict[str, Any]],
) -> Dict[str, Any]:
    """Paired-verified tactical diagnosis of `active_eval` with per-cell, per-phase, & per-skill telemetry."""
    all_evals = dict(library_evals)
    all_evals[active_name] = active_eval
    keys = sorted(all_evals.keys())
    for k in keys:
        if k != active_name:
            _check_paired_strict(active_eval, all_evals[k])

    eps_act = active_eval["episodes"]
    n = len(eps_act)
    type_a_idx: List[int] = []
    type_c_idx: List[int] = []
    type_a_solvers: Counter = Counter()
    by_cell = {c: dict(n=0, active_wins=0, active_losses=0, type_A_solvable=0, type_C_common_fail=0) for c in CELLS}

    skill_win_steps: Counter = Counter()
    skill_loss_steps: Counter = Counter()
    skill_invoc_sum: Counter = Counter()
    par_rates: List[float] = []
    type_c_eps: List[Dict[str, Any]] = []

    for i, ep in enumerate(eps_act):
        cell = opening_cell_from_label(ep["opening_regime"])
        by_cell[cell]["n"] += 1
        won = bool(active_eval["outcomes"][i])
        tel = ep.get("planner_telemetry", {})
        par_rates.append(float(tel.get("parallel_group_rate", 0.0)))
        for sid, cnt in tel.get("skill_step_counts", {}).items():
            if won:
                skill_win_steps[sid] += int(cnt)
            else:
                skill_loss_steps[sid] += int(cnt)
        for sid, cnt in tel.get("skill_invocation_counts", {}).items():
            skill_invoc_sum[sid] += int(cnt)

        other_w = [k for k in keys if k != active_name and bool(all_evals[k]["outcomes"][i])]
        if won:
            by_cell[cell]["active_wins"] += 1
        else:
            by_cell[cell]["active_losses"] += 1
            if other_w:
                type_a_idx.append(i)
                by_cell[cell]["type_A_solvable"] += 1
                for ow in other_w:
                    type_a_solvers[ow] += 1
            else:
                type_c_idx.append(i)
                by_cell[cell]["type_C_common_fail"] += 1
                type_c_eps.append(ep)

    def _anatomy(sub: List[Dict[str, Any]]) -> Dict[str, Any]:
        if not sub:
            return dict(count=0)
        return dict(
            count=len(sub),
            close_losses_ret12p=sum(1 for e in sub if float(e.get("ep_return", 0.0)) >= 12.0),
            mean_init_spread=_mean_r([e["opening_regime"]["max_ally_spread"] for e in sub]),
            mean_engage_spread=_mean_r([e["bd"]["engage_spread"] for e in sub]),
            mean_focus_conc=_mean_r([e["bd"]["focus_conc"] for e in sub]),
            mean_first_death_step=_mean_r([e["diag"]["first_death_step"] for e in sub]),
            mean_multi_drop=_mean_r([e["diag"]["multi_drop_steps"] for e in sub]),
            mean_ep_len=_mean_r([e["ep_len"] for e in sub], 1),
            mean_rare_count=_mean_r([e["opening_regime"].get("rare_count", 0) for e in sub]),
            mean_parallel_rate=_mean_r([e.get("planner_telemetry", {}).get("parallel_group_rate", 0.0) for e in sub]),
        )

    tot_steps_all = max(1, sum(skill_win_steps.values()) + sum(skill_loss_steps.values()))
    all_sids = sorted(set(skill_win_steps.keys()) | set(skill_loss_steps.keys()))
    skill_usage = {
        sid: dict(
            step_share=round((skill_win_steps[sid] + skill_loss_steps[sid]) / tot_steps_all, 4),
            mean_invocations_per_ep=round(skill_invoc_sum[sid] / max(1, n), 2),
            win_step_ratio=round(skill_win_steps[sid] / max(1, skill_win_steps[sid] + skill_loss_steps[sid]), 4),
        )
        for sid in all_sids
    }

    cross_table: Dict[str, Dict[str, Dict[str, int]]] = {c: {} for c in CELLS}
    for k in keys:
        if k == active_name:
            continue
        ev_k = all_evals[k]
        for c in CELLS:
            sv = ls = nc = 0
            for ei, ek in zip(eps_act, ev_k["episodes"]):
                if opening_cell_from_label(ei["opening_regime"]) != c:
                    continue
                nc += 1
                iw, kw = int(ei["won"]), int(ek["won"])
                sv += int(iw == 0 and kw == 1)
                ls += int(iw == 1 and kw == 0)
            if sv > 0 or ls > 0:
                cross_table[c][k] = dict(n=nc, saved=sv, lost=ls, net=sv - ls)

    return dict(
        active_plan_name=active_name,
        n=n,
        active_wins=int(active_eval["wins"]),
        active_win_rate=round(float(active_eval["wins"]) / max(1, n), 4),
        library_union_wins=int(n - len(type_c_idx)),
        mean_parallel_group_rate=_mean_r(par_rates),
        failure_counts=dict(
            total_active_losses=int(n - active_eval["wins"]),
            type_A_misrouted_solvable=len(type_a_idx),
            type_C_true_common_fail=len(type_c_idx),
        ),
        type_A_solvers=dict(type_a_solvers),
        by_cell_summary=by_cell,
        skill_usage_summary=skill_usage,
        cell_x_plan_cross_table=cross_table,
        type_C_common_fail_anatomy_by_cell={
            c: _anatomy([e for e in type_c_eps if opening_cell_from_label(e["opening_regime"]) == c]) for c in CELLS
        },
        active_losses_anatomy_by_cell={
            c: _anatomy([e for e in eps_act if (not e["won"]) and opening_cell_from_label(e["opening_regime"]) == c]) for c in CELLS
        },
        library_plan_wins={k: int(all_evals[k]["wins"]) for k in keys},
    )


def build_skill_capability_card_v9(
    reference_eval: Dict[str, Any],
    probe_eval: Dict[str, Any],
    skill_id: str,
    archetype: str,
    *,
    policy_sha: str,
    reference_name: str,
    probe_description: str,
) -> Dict[str, Any]:
    """Provenance-stamped capability card for a V9 skill inside a live multi-group tactical program."""
    _check_paired_strict(reference_eval, probe_eval)
    cmp_all = compare(probe_eval["outcomes"], reference_eval["outcomes"])
    eps_r, eps_p = reference_eval["episodes"], probe_eval["episodes"]
    n = len(eps_p)

    act_changed = sum(
        1
        for er, ep in zip(eps_r, eps_p)
        if er.get("planner_telemetry", {}).get("actions_sha256") != ep.get("planner_telemetry", {}).get("actions_sha256")
    )
    shares = [float(ep.get("planner_telemetry", {}).get("skill_step_shares", {}).get(skill_id, 0.0)) for ep in eps_p]
    invocs = [int(ep.get("planner_telemetry", {}).get("skill_invocation_counts", {}).get(skill_id, 0)) for ep in eps_p]
    par_rates = [float(ep.get("planner_telemetry", {}).get("parallel_group_rate", 0.0)) for ep in eps_p]
    used_eps = sum(1 for v in invocs if v > 0)

    by_cell = {}
    for c in CELLS:
        sv = ls = nc = rw = pw = 0
        for er, ep in zip(eps_r, eps_p):
            if opening_cell_from_label(er["opening_regime"]) != c:
                continue
            nc += 1
            r_w, p_w = int(er["won"]), int(ep["won"])
            rw += r_w
            pw += p_w
            sv += int(r_w == 0 and p_w == 1)
            ls += int(r_w == 1 and p_w == 0)
        by_cell[c] = dict(n=nc, ref_wins=rw, probe_wins=pw, saved=sv, lost=ls, net=sv - ls)

    return dict(
        skill_id=skill_id,
        archetype=archetype,
        provenance=dict(
            policy_sha=policy_sha[:16],
            reference_name=reference_name,
            probe_description=probe_description,
            panel_sha=str(reference_eval.get("panel_sha256", ""))[:16],
        ),
        reference_wins=int(reference_eval["wins"]),
        probe_wins=int(probe_eval["wins"]),
        n=n,
        paired_vs_reference=dict(
            net=cmp_all["net"],
            saved=cmp_all["saved"],
            lost=cmp_all["lost"],
            pp=round(cmp_all["pp"], 2),
            p=round(cmp_all["p"], 5),
        ),
        episodes_skill_used=int(used_eps),
        action_changed_episodes=int(act_changed),
        mean_step_share=_mean_r(shares, 4),
        mean_invocations_per_ep=_mean_r(invocs, 2),
        mean_parallel_group_rate=_mean_r(par_rates, 4),
        by_cell=by_cell,
    )


def autonomous_qd_task_v9(round_idx: int, active_eval: Dict[str, Any], existing_skills: Sequence[str]) -> Dict[str, Any]:
    """Zero-LLM deterministic QD/niche skill explorer for ② `Exploration-Only` & ③ `Decoupled` (rounds 1..3)."""
    cell_losses = {c: 0 for c in CELLS}
    for e in active_eval["episodes"]:
        if not e["won"]:
            cell_losses[opening_cell_from_label(e["opening_regime"])] += 1
    ranked = sorted(CELLS, key=lambda c: (-cell_losses[c], c))
    worst = ranked[0]
    top2 = ranked[:2]

    if round_idx == 1:
        # Niche 1: Isolated ally rescue & dispersed partner sync engagement
        spread_worst = "spread_balanced" if cell_losses["spread_balanced"] >= cell_losses["spread_melee"] else "spread_melee"
        task = dict(
            skill_name=f"auto_r1_isolated_rescue_{spread_worst}"[:38],
            behavior_archetype="isolated_ally_rescue",
            parent_skill_id="sk_regroup_form",
            target_cells=[spread_worst, "spread_melee" if spread_worst == "spread_balanced" else "spread_balanced"],
            active_phase="any",
            target_group="isolated_ally",
            partner_group="nearest_ally_to_isolated",
            role="support",
            goal_mode="isolated_ally",
            trigger_hints=dict(
                min_live_spread=4.0,
                max_live_spread=40.0,
                require_pressured_ranged=False,
                hp_thresh=0.65,
                threat_dist=0.58,
                require_enemy_splash_or_clump=False,
                require_low_hp_enemy=False,
                require_isolated_ally=True,
            ),
            reward_weights=dict(w_subgoal_geom=0.70, w_focus_kill=0.45, w_survival_hp=0.60, w_cooldown_tempo=0.20),
            need="Autonomous niche 1: rendezvous isolated teammates before staggered deaths in dispersed layouts.",
            expected_tactical_change="Pair isolated ally with nearest teammate to converge safely and re-enter battle together.",
        )
    elif round_idx == 2:
        # Niche 2: Pursuit low-HP enemies & hold formation in worst cells
        task = dict(
            skill_name=f"auto_r2_pursuit_hold_{worst}"[:38],
            behavior_archetype="pursuit_and_hold",
            parent_skill_id="sk_focus_fire",
            target_cells=top2,
            active_phase="mid_battle",
            target_group="high_hp_allies",
            partner_group="low_hp_allies",
            role="pursuit",
            goal_mode="weakest_enemy",
            trigger_hints=dict(
                min_live_spread=0.0,
                max_live_spread=40.0,
                require_pressured_ranged=False,
                hp_thresh=0.65,
                threat_dist=0.58,
                require_enemy_splash_or_clump=False,
                require_low_hp_enemy=True,
                require_isolated_ally=False,
            ),
            reward_weights=dict(w_subgoal_geom=0.35, w_focus_kill=0.90, w_survival_hp=0.45, w_cooldown_tempo=0.30),
            need="Autonomous niche 2: convert low-HP enemy targets into confirmed kills while low-HP allies hold safely.",
            expected_tactical_change="High-HP units secure finishing kills without over-exposing wounded allies.",
        )
    else:
        # Niche 3: Anti-splash spread & cooldown tempo in highest-loss cell
        task = dict(
            skill_name=f"auto_r3_tempo_spread_{worst}"[:38],
            behavior_archetype="cooldown_kite_tempo",
            parent_skill_id="sk_kite_cooldown",
            target_cells=[worst],
            active_phase="first_contact",
            target_group="all_ranged",
            partner_group="all_melee",
            role="ranged_dps",
            goal_mode="flank_spread",
            trigger_hints=dict(
                min_live_spread=0.0,
                max_live_spread=40.0,
                require_pressured_ranged=False,
                hp_thresh=0.65,
                threat_dist=0.58,
                require_enemy_splash_or_clump=False,
                require_low_hp_enemy=False,
                require_isolated_ally=False,
            ),
            reward_weights=dict(w_subgoal_geom=0.55, w_focus_kill=0.65, w_survival_hp=0.55, w_cooldown_tempo=0.65),
            need="Autonomous niche 3: first-contact ranged cooldown kiting paired with melee screening.",
            expected_tactical_change="Improve first-contact trade efficiency in highest-loss cell via synchronized weapon-cooldown stepping.",
        )

    validate_skill_task_v9(task, existing_skills)
    return task


def statistical_tactical_selector_v9(
    base_program: Dict[str, Any],
    base_eval: Dict[str, Any],
    probe_entries: Dict[str, Tuple[Dict[str, Any], Dict[str, Any]]],
    *,
    min_cell_net: int = 2,
) -> Dict[str, Any]:
    """Zero-LLM empirical statistical selector for Group ② `Exploration-Only`.

    Selects discovered skills whose per-cell paired gain over `base_eval` is >= `min_cell_net`
    and inserts them with narrowed winning `opening_cells` into `base_program`.
    """
    prog = sanitize_program_v9(base_program)
    prog["plan_name"] = "exploration_only_stat_v9"
    prog["rationale"] = "Non-LLM statistical cell-level selector over autonomous learned skills."
    scored_rules: List[Tuple[int, Dict[str, Any]]] = []

    for sid, (ev_probe, trial_rule) in probe_entries.items():
        _check_paired_strict(base_eval, ev_probe)
        good_cells = []
        tot_net = 0
        for c in CELLS:
            sv = ls = 0
            for eb, ep in zip(base_eval["episodes"], ev_probe["episodes"]):
                if opening_cell_from_label(eb["opening_regime"]) != c:
                    continue
                bw, pw = int(eb["won"]), int(ep["won"])
                sv += int(bw == 0 and pw == 1)
                ls += int(bw == 1 and pw == 0)
            if (sv - ls) >= min_cell_net:
                good_cells.append(c)
                tot_net += sv - ls
        if good_cells:
            r_copy = json.loads(json.dumps(trial_rule))
            r_copy["when"]["opening_cells"] = good_cells
            scored_rules.append((tot_net, r_copy))

    scored_rules.sort(key=lambda x: -x[0])
    pre = [r for r in prog["tactical_rules"] if r["when"]["phase"] == "pre_contact"]
    rest = [r for r in prog["tactical_rules"] if r["when"]["phase"] != "pre_contact"]
    for _net, rc in scored_rules:
        if rc["when"]["phase"] == "pre_contact":
            pre.insert(0, rc)
        else:
            rest.insert(0, rc)
    prog["tactical_rules"] = [*pre, *rest][:10]
    return prog
