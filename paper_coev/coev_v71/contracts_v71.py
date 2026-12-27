"""BiCoSkill V7.1 Contracts, Strict Semantic Validation, Deduplicated Kill Tracking, & Faithful Verifiers.

Fixes ALL contract/reward/verifier counterexamples from `20261218_v7_precheck`:
  1. Unexecutable contract prevented BEFORE saving:
       `primary_role == 'pressured_ranged'` STRICTLY requires `trigger.kind == 'pressured_ranged'`;
       `trigger.kind == 'ranged_on_contact'` STRICTLY requires `primary_role == 'all_ranged'`.
  2. Kill-tracking counterexample fixed:
       An enemy disappearing from vision (`prev_en_vis=True -> en_vis=False`) is NEVER counted as a kill
       and NEVER rewarded (`unknown_disappear_events += 1` only!). A confirmed kill is counted AT MOST
       ONCE per unique enemy slot `j` when observed transitioning `prev_en_vit[j] > 1e-4` -> `en_vis[j]=True
       and en_vit[j] <= 1e-4`.
  3. Explicit, transparent per-class local verifier contracts (no mismatch between prompt & code!):
       - `opening_pre`: 0 ally deaths, team_hp_drop <= 0.15, rally converged or spread_reduction >= 0.30.
       - `cross_role_parallel`: 0 ally deaths, primary alive, team_hp_drop <= 0.28, escaped or weighted dmg >= 0.35.
       - `role_specialist`: 0 ally deaths, team_hp_drop <= 0.28, spacing >= 1.50, weighted dmg >= 0.45.
       - `phased_handover (first_contact_window)`: 0 ally deaths, team_hp_drop <= 0.25, spacing >= 1.55, weighted dmg >= 0.60 or confirmed kill >= 1.
       - `phased_handover (endgame_low_count)`: <= 1 ally death, >= 1 survivor, weighted dmg >= 0.80 or confirmed kill >= 1.
"""
from __future__ import annotations

from typing import Any, Dict, Optional, Set, Tuple

import numpy as np

from paper_coev.coev_options.options import extract_ally_xy_vit
from paper_coev.coev_v51.stage2_multirole import per_enemy_visibility_and_vitality
from paper_coev.coev_v61.contracts_v61 import (
    CELLS,
    PRIMARY_ROLES,
    SCOPES,
    SKILL_CLASSES,
    SUPPORT_MODES,
    TRIGGER_KINDS,
    any_enemy_visible,
    build_alive_role_partition,
    canonical_contract_cross_role_parallel,
    canonical_contract_opening_pre,
    canonical_contract_phased_handover,
    canonical_contract_role_specialist,
    check_trigger_predicate,
    functional_contract_schema,
    opening_cell_from_label,
    opening_info_from_obs,
    opening_matches_scope,
    spec_matches_scope,
    validate_contract_semantics as _base_validate,
)
from paper_coev.coev_v7.contracts_v7 import _nearest_enemy_dist_per_agent

VERIFIER_SPEC_SUMMARY = {
    "opening_pre": "0 ally deaths, no hp_drop_abort, team_hp_drop <= 0.15, rally_hold >= 2 or centroid <= radius or spread_reduction >= 0.30",
    "cross_role_parallel": "0 ally deaths, primary alive, no hp_drop_abort, team_hp_drop <= 0.28, escaped threat or weakest_target_weighted_dmg >= 0.35 or confirmed_kill >= 1",
    "role_specialist": "0 ally deaths, no hp_drop_abort, team_hp_drop <= 0.28, final_min_spacing >= 1.50, weakest_target_weighted_dmg >= 0.45 or confirmed_kill >= 1",
    "phased_handover:first_contact_window": "0 ally deaths, no hp_drop_abort, team_hp_drop <= 0.25, final_min_spacing >= 1.55, weakest_target_weighted_dmg >= 0.60 or confirmed_kill >= 1",
    "phased_handover:endgame_low_count": "<= 1 ally death, >= 1 alive ally, no hp_drop_abort, weakest_target_weighted_dmg >= 0.80 or confirmed_kill >= 1",
}


def validate_contract_semantics_v71(contract: Dict[str, Any]) -> None:
    """Strict executable semantic validation preventing empty-mask / unexecutable contracts."""
    _base_validate(contract)
    scls = str(contract["skill_class"])
    tkind = str(contract["trigger"]["kind"])
    prole = str(contract["roles"]["primary_role"])
    smode = str(contract["roles"]["support_mode"])

    if prole == "pressured_ranged" and tkind != "pressured_ranged":
        raise ValueError(
            f"Unexecutable contract: primary_role='pressured_ranged' requires trigger.kind='pressured_ranged' (got '{tkind}')"
        )
    if tkind == "ranged_on_contact" and prole != "all_ranged":
        raise ValueError(
            f"Unexecutable contract: trigger.kind='ranged_on_contact' requires primary_role='all_ranged' (got '{prole}')"
        )
    if scls == "role_specialist" and tkind == "pressured_ranged" and prole != "pressured_ranged":
        raise ValueError("role_specialist with trigger='pressured_ranged' must use primary_role='pressured_ranged'")
    if scls != "cross_role_parallel" and smode != "none":
        raise ValueError(f"Non-cross_role skill_class '{scls}' must use support_mode='none' (got '{smode}')")
    if float(contract["trigger"]["min_spread"]) > float(contract["trigger"]["max_spread"]):
        raise ValueError("trigger.min_spread must be <= trigger.max_spread")


class FunctionalSkillWindowV71:
    """Audited V7.1 window tracker: non-zero anti-splash spacing, zero-false-kill tracking, & strict verifiers."""

    def __init__(
        self,
        contract: Dict[str, Any],
        init_obs: np.ndarray,
        primary_id: Optional[int] = None,
        override_support_mode: Optional[str] = None,
        race: str = "protoss",
    ):
        validate_contract_semantics_v71(contract)
        self.contract = contract
        self.race = race
        self.n_agents = int(init_obs.shape[0])
        self.primary_id = primary_id
        self.support_mode = str(override_support_mode if override_support_mode is not None else contract["roles"]["support_mode"])
        self.primary_role = str(contract["roles"]["primary_role"])

        self.p_mask, self.s_mask, self.b_mask, alive = build_alive_role_partition(
            init_obs, self.primary_role, self.support_mode, primary_id=primary_id, race=race
        )
        self.t = 0
        self.rally_hold = 0
        self.exit_reason = "active"

        xy, vit, _ = extract_ally_xy_vit(init_obs, race)
        vit_clean = np.where(alive, vit, 0.0)
        self.init_entry_mask = alive.copy()
        self.init_alive_count = int(alive.sum())
        self.init_team_vit_sum = float(vit_clean[self.init_entry_mask].sum())

        self.prev_xy = xy.copy()
        self.prev_vit = vit_clean.copy()
        self.prev_alive = alive.copy()
        self.prev_en_dist = _nearest_enemy_dist_per_agent(init_obs, race)
        self.init_centroid_dist = self._max_centroid_dist(xy, alive)
        self.prev_centroid_dist = self.init_centroid_dist
        self.init_primary_mask = self.p_mask.copy()
        self.init_primary_alive = int(self.p_mask.sum())
        self.init_primary_en_dist = (
            float(self.prev_en_dist[primary_id]) if (primary_id is not None and 0 <= primary_id < self.n_agents) else 1.0
        )
        self.prev_en_vis, self.prev_en_vit = per_enemy_visibility_and_vitality(init_obs, race)

        self.confirmed_killed_slots: Set[int] = set()
        self.cum_tracked_enemy_dmg = 0.0
        self.cum_weakest_weighted_dmg = 0.0
        self.enemy_kills_in_window = 0
        self.unknown_disappear_events = 0
        self.primary_agent_steps = 0
        self.support_person_steps = 0
        self.allies_lost_in_window = 0
        self.role_deaths_in_window = 0
        self.cum_shaping_reward = 0.0
        self.last_geom_term = 0.0
        self.last_min_spacing = self._mean_min_ally_dist(xy, self.p_mask, alive)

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
        self.t += 1
        xy, vit_raw, alive_raw = extract_ally_xy_vit(next_obs, self.race)
        alive = np.asarray(alive_raw, dtype=bool)
        vit = np.where(alive, vit_raw, 0.0)
        en_vis, en_vit = per_enemy_visibility_and_vitality(next_obs, self.race)
        en_dist = _nearest_enemy_dist_per_agent(next_obs, self.race)

        # 1. STRICT anti-false-kill tracking: disappearing from vision is NEVER counted as a kill!
        step_en_dmg = 0.0
        step_weighted_dmg = 0.0
        step_kills = 0
        vis_prev_idx = [j for j in range(len(self.prev_en_vis)) if bool(self.prev_en_vis[j]) and float(self.prev_en_vit[j]) > 1e-4]
        weakest_prev = min(vis_prev_idx, key=lambda j: float(self.prev_en_vit[j])) if vis_prev_idx else None

        for j in range(len(en_vis)):
            if bool(self.prev_en_vis[j]) and bool(en_vis[j]):
                dmg = max(0.0, float(self.prev_en_vit[j] - en_vit[j]))
                step_en_dmg += dmg
                if j == weakest_prev or float(self.prev_en_vit[j]) <= 0.45:
                    step_weighted_dmg += dmg * 1.5
                else:
                    step_weighted_dmg += dmg * 0.5
                # Deduplicated confirmed kill ONLY on observed HP -> 0 while visible!
                if (j not in self.confirmed_killed_slots) and float(self.prev_en_vit[j]) > 1e-4 and float(en_vit[j]) <= 1e-4:
                    self.confirmed_killed_slots.add(j)
                    step_kills += 1
            elif bool(self.prev_en_vis[j]) and (not bool(en_vis[j])):
                # Strictly record as unknown disappearance; ZERO kill credit or reward!
                self.unknown_disappear_events += 1

        self.cum_tracked_enemy_dmg += step_en_dmg
        self.cum_weakest_weighted_dmg += step_weighted_dmg
        self.enemy_kills_in_window += step_kills

        # 2. Alive person-step accounting
        self.primary_agent_steps += int((self.p_mask & self.prev_alive).sum())
        self.support_person_steps += int((self.s_mask & self.prev_alive).sum())

        # 3. Fixed-denominator survival & step death penalty
        p_init_idx = np.where(self.init_primary_mask)[0]
        prev_p_vit = float(self.prev_vit[p_init_idx].sum()) / max(1, len(p_init_idx))
        curr_p_vit = float(vit[p_init_idx].sum()) / max(1, len(p_init_idx))
        p_vit_loss = max(0.0, prev_p_vit - curr_p_vit)

        step_deaths = int((self.prev_alive & (~alive)).sum())
        curr_team_vit_sum = float(vit[self.init_entry_mask].sum())
        team_hp_drop = max(0.0, (self.init_team_vit_sum - curr_team_vit_sum) / max(1, self.init_alive_count))
        self.allies_lost_in_window = max(0, self.init_alive_count - int((self.init_entry_mask & alive).sum()))
        self.role_deaths_in_window = max(0, self.init_primary_alive - int((self.init_primary_mask & alive).sum()))

        scls = self.contract["skill_class"]
        trig = self.contract["trigger"]
        rw = self.contract["reward_weights"]
        ho = self.contract["handover"]

        # 4. Faithful non-zero geometry / spacing / separation shaping for ALL 4 skill classes
        cur_cdist = self._max_centroid_dist(xy, alive)
        cur_sp = self._mean_min_ally_dist(xy, self.p_mask, alive)
        self.last_min_spacing = cur_sp

        if scls == "opening_pre":
            geom_term = float(np.clip((self.prev_centroid_dist - cur_cdist) / 4.0, -0.5, 0.5))
            if cur_cdist <= float(trig["rally_radius"]):
                self.rally_hold += 1
            else:
                self.rally_hold = 0
        elif scls == "phased_handover":
            prev_sp = self._mean_min_ally_dist(self.prev_xy, self.p_mask, self.prev_alive)
            geom_term = float(np.clip((max(0.0, 2.4 - prev_sp) - max(0.0, 2.4 - cur_sp)) * 0.6, -0.35, 0.35))
        elif scls == "cross_role_parallel":
            prev_sp = self._mean_min_ally_dist(self.prev_xy, self.p_mask, self.prev_alive)
            clump_delta = max(0.0, 2.2 - prev_sp) - max(0.0, 2.2 - cur_sp)
            sep_delta = float(en_dist[self.primary_id] - self.prev_en_dist[self.primary_id]) if (self.primary_id is not None and bool(alive[self.primary_id])) else 0.0
            geom_term = float(np.clip(0.4 * clump_delta + 1.2 * sep_delta, -0.4, 0.4))
        else:
            prev_sp = self._mean_min_ally_dist(self.prev_xy, self.p_mask, self.prev_alive)
            geom_term = float(np.clip((max(0.0, 2.3 - prev_sp) - max(0.0, 2.3 - cur_sp)) * 0.55, -0.35, 0.35))

        self.last_geom_term = geom_term
        shaping = (
            float(rw["w_spacing_or_rally"]) * geom_term
            + float(rw["w_focus_damage"]) * (float(np.clip(step_weighted_dmg, 0.0, 2.5)) * 0.45 + 0.35 * step_kills)
            - float(rw["w_survival_hp"]) * (p_vit_loss * 1.5 + 0.80 * step_deaths)
        )
        self.cum_shaping_reward += shaping

        # Dynamically clear dead units from active masks
        self.p_mask = self.p_mask & alive
        self.s_mask = self.s_mask & alive
        self.b_mask = ~(self.p_mask | self.s_mask)

        # 5. Termination / handover predicates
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
        elif not np.any(self.p_mask):
            win_done = True
            self.exit_reason = "all_primary_dead"
        elif self.t >= int(trig["max_window_steps"]):
            win_done = True
            self.exit_reason = "horizon_done"

        if win_done and not env_done:
            hb = 0.0
            if self.exit_reason == "hp_drop_abort":
                hb -= 0.40 * float(rw["w_survival_hp"])
            elif self.allies_lost_in_window == 0 and self.enemy_kills_in_window >= 1:
                hb += 0.35
            shaping += hb
            self.cum_shaping_reward += hb

        self.prev_xy = xy.copy()
        self.prev_vit = vit.copy()
        self.prev_alive = alive.copy()
        self.prev_en_dist = en_dist.copy()
        self.prev_centroid_dist = cur_cdist
        self.prev_en_vis = en_vis
        self.prev_en_vit = en_vit

        local_ok = self._evaluate_strict_local_success(cur_cdist, cur_sp, team_hp_drop, alive, en_dist)
        info = dict(
            t=self.t,
            exit_reason=self.exit_reason,
            local_success=bool(local_ok),
            cum_tracked_enemy_dmg=round(self.cum_tracked_enemy_dmg, 4),
            cum_weakest_weighted_dmg=round(self.cum_weakest_weighted_dmg, 4),
            enemy_kills_in_window=int(self.enemy_kills_in_window),
            unknown_disappear_events=int(self.unknown_disappear_events),
            primary_agent_steps=int(self.primary_agent_steps),
            support_person_steps=int(self.support_person_steps),
            allies_lost_in_window=int(self.allies_lost_in_window),
            role_deaths_in_window=int(self.role_deaths_in_window),
            final_min_spacing=round(cur_sp, 4),
            spread_reduction=round((self.init_centroid_dist - cur_cdist) / max(1e-5, self.init_centroid_dist), 4),
            team_hp_drop=round(team_hp_drop, 6),
        )
        return float(shaping), win_done, info

    def _evaluate_strict_local_success(
        self,
        cur_cdist: float,
        cur_sp: float,
        team_hp_drop: float,
        alive: np.ndarray,
        en_dist: np.ndarray,
    ) -> bool:
        scls = self.contract["skill_class"]
        if self.exit_reason in ("hp_drop_abort", "primary_died", "all_primary_dead"):
            return False

        if scls == "opening_pre":
            spread_red = (self.init_centroid_dist - cur_cdist) / max(1e-5, self.init_centroid_dist)
            converged = (self.rally_hold >= 2) or (cur_cdist <= float(self.contract["trigger"]["rally_radius"])) or (spread_red >= 0.30)
            return bool(converged and self.allies_lost_in_window == 0 and team_hp_drop <= 0.15)

        if scls == "cross_role_parallel":
            if self.primary_id is None or not bool(alive[self.primary_id]):
                return False
            escaped = float(en_dist[self.primary_id]) >= max(0.55, self.init_primary_en_dist + 0.08)
            impact = escaped or (self.cum_weakest_weighted_dmg >= 0.35) or (self.enemy_kills_in_window >= 1)
            return bool(self.allies_lost_in_window == 0 and team_hp_drop <= 0.28 and impact)

        if scls == "role_specialist":
            return bool(
                self.role_deaths_in_window == 0
                and self.allies_lost_in_window == 0
                and team_hp_drop <= 0.28
                and cur_sp >= 1.50
                and (self.cum_weakest_weighted_dmg >= 0.45 or self.enemy_kills_in_window >= 1)
            )

        trig_kind = str(self.contract["trigger"]["kind"])
        if trig_kind == "first_contact_window":
            return bool(
                self.allies_lost_in_window == 0
                and team_hp_drop <= 0.25
                and cur_sp >= 1.55
                and (self.cum_weakest_weighted_dmg >= 0.60 or self.enemy_kills_in_window >= 1)
            )
        return bool(
            int(alive.sum()) >= 1
            and self.allies_lost_in_window <= 1
            and (self.enemy_kills_in_window >= 1 or self.cum_weakest_weighted_dmg >= 0.80)
        )
