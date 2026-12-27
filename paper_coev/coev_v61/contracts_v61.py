"""BiCoSkill V6.1 Contracts, Alive-Safe Role Partitioning, and Fixed-Denominator Verifiers."""
from __future__ import annotations

from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np

from paper_coev.coev_options.options import extract_ally_xy_vit
from paper_coev.coev_v5.coordinator_v5 import resolve_roles
from paper_coev.coev_v51.stage2_multirole import per_enemy_visibility_and_vitality
from paper_coev.coev_v5_loop.p2_multirole import _extract_unit_types
from paper_coev.coev_v6.contracts import (
    CELLS,
    PRIMARY_ROLES,
    SCOPES,
    SKILL_CLASSES,
    SUPPORT_MODES,
    TRIGGER_KINDS,
    any_enemy_visible,
    canonical_contract_cross_role_parallel,
    canonical_contract_opening_pre,
    canonical_contract_phased_handover,
    canonical_contract_role_specialist,
    check_trigger_predicate,
    detect_pressured_ranged,
    functional_contract_schema,
    opening_cell_from_label,
    opening_info_from_obs,
    opening_matches_scope,
    spec_matches_scope,
    validate_contract_semantics,
)


def build_alive_role_partition(
    obs: np.ndarray,
    primary_role: str,
    support_mode: str,
    primary_id: Optional[int] = None,
    race: str = "protoss",
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Return strictly disjoint (primary_mask, support_mask, backbone_mask, alive_mask) of shape [n_agents].

    FIX (20261216_v6_audit §4.3):
      - Dead agents are NEVER included in `primary_mask` or `support_mask` (even for `primary_role='all_allies'`).
      - Dead agents fall into `backbone_mask` ONLY for partition completeness (`resolve_roles`), while
        `alive_mask` is ALWAYS returned separately and intersected with training/execution masks so dead
        slots NEVER pollute advantage normalization or policy loss denominators!
    """
    n = int(obs.shape[0])
    xy, vit, alive = extract_ally_xy_vit(obs, race)
    alive_b = np.asarray(alive, dtype=bool)
    utypes = _extract_unit_types(obs, race)  # 0=stalker, 1=zealot, 2=colossus

    p_mask = np.zeros(n, dtype=bool)
    s_mask = np.zeros(n, dtype=bool)

    if primary_role == "all_allies":
        p_mask[alive_b] = True
    elif primary_role == "all_ranged":
        for i in range(n):
            if alive_b[i] and int(utypes[i]) != 1:
                p_mask[i] = True
    elif primary_role == "all_melee":
        for i in range(n):
            if alive_b[i] and int(utypes[i]) == 1:
                p_mask[i] = True
    elif primary_role == "pressured_ranged":
        if primary_id is not None and 0 <= primary_id < n and alive_b[primary_id]:
            p_mask[primary_id] = True
    else:
        raise ValueError(f"Unknown primary_role: {primary_role}")

    others = [i for i in range(n) if (not p_mask[i]) and alive_b[i]]
    if support_mode == "none" or not others:
        pass
    elif support_mode == "all_melee":
        for i in others:
            if int(utypes[i]) == 1:
                s_mask[i] = True
    elif support_mode in ("nearest_melee", "nearest_ally"):
        if primary_id is not None and 0 <= primary_id < n and alive_b[primary_id]:
            anchor_xy = xy[primary_id]
        elif np.any(p_mask):
            anchor_xy = xy[p_mask].mean(axis=0)
        elif np.any(alive_b):
            anchor_xy = xy[alive_b].mean(axis=0)
        else:
            anchor_xy = xy.mean(axis=0)
        pool = [i for i in others if int(utypes[i]) == 1] if support_mode == "nearest_melee" else others
        if pool:
            pool.sort(key=lambda idx: (round(float(np.linalg.norm(xy[idx] - anchor_xy)), 5), -round(float(vit[idx]), 5), idx))
            s_mask[pool[0]] = True
    else:
        raise ValueError(f"Unknown support_mode: {support_mode}")

    # Guarantee dead agents NEVER appear in primary or support masks
    p_mask &= alive_b
    s_mask &= alive_b
    b_mask = ~(p_mask | s_mask)
    resolve_roles(
        {
            "primary": [bool(x) for x in p_mask],
            "support": [bool(x) for x in s_mask],
            "backbone": [bool(x) for x in b_mask],
        },
        n,
    )
    return p_mask, s_mask, b_mask, alive_b


class FunctionalSkillWindowV61:
    """Audited V6.1 functional skill window tracker with alive-safe masks & fixed-denominator team loss.

    Fixes ALL defects from `20261216_v6_audit`:
      1. `p_mask` and `s_mask` are intersected with `alive` at entry AND dynamically updated on every step `t`
         so fallen units immediately leave active training masks (`dead_slots_in_mask == 0` guaranteed!).
      2. `team_hp_drop` uses the FIXED set of alive allies at window entry (`init_entry_mask`, denominator
         `init_alive_count`), with dead units contributing `0.0` vitality—so 3->2 full-HP allies registers
         exact `team_hp_drop = 0.333333` and `allies_lost_in_window = 1`!
      3. Enemy damage is counted STRICTLY on enemy slots continuously visible at both `t-1` and `t`.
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
        self.init_centroid_dist = self._max_centroid_dist(xy, alive)
        self.prev_centroid_dist = self.init_centroid_dist
        self.init_primary_mask = self.p_mask.copy()
        self.init_primary_alive = int(self.p_mask.sum())
        self.prev_en_vis, self.prev_en_vit = per_enemy_visibility_and_vitality(init_obs, race)

        self.cum_tracked_enemy_dmg = 0.0
        self.unknown_disappear_events = 0
        self.primary_agent_steps = 0
        self.support_person_steps = 0
        self.allies_lost_in_window = 0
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
        """Update tracker on transition to next_obs; dynamically clears dead units from masks."""
        self.t += 1
        xy, vit_raw, alive_raw = extract_ally_xy_vit(next_obs, self.race)
        alive = np.asarray(alive_raw, dtype=bool)
        vit = np.where(alive, vit_raw, 0.0)
        en_vis, en_vit = per_enemy_visibility_and_vitality(next_obs, self.race)

        # Clean visibility-safe continuous enemy damage tracking
        step_en_dmg = 0.0
        for j in range(len(en_vis)):
            if bool(self.prev_en_vis[j]) and bool(en_vis[j]):
                step_en_dmg += max(0.0, float(self.prev_en_vit[j] - en_vit[j]))
            elif bool(self.prev_en_vis[j]) and (not bool(en_vis[j])):
                self.unknown_disappear_events += 1
        self.cum_tracked_enemy_dmg += step_en_dmg

        # Active alive person-step accounting (using masks that were alive at step t-1!)
        self.primary_agent_steps += int((self.p_mask & self.prev_alive).sum())
        self.support_person_steps += int((self.s_mask & self.prev_alive).sum())

        # Fixed-denominator primary & team vitality loss (dead units contribute 0.0!)
        p_init_idx = np.where(self.init_primary_mask)[0]
        prev_p_vit = float(self.prev_vit[p_init_idx].sum()) / max(1, len(p_init_idx))
        curr_p_vit = float(vit[p_init_idx].sum()) / max(1, len(p_init_idx))
        p_vit_loss = max(0.0, prev_p_vit - curr_p_vit)

        curr_team_vit_sum = float(vit[self.init_entry_mask].sum())
        team_hp_drop = max(0.0, (self.init_team_vit_sum - curr_team_vit_sum) / max(1, self.init_alive_count))
        self.allies_lost_in_window = max(0, self.init_alive_count - int((self.init_entry_mask & alive).sum()))

        scls = self.contract["skill_class"]
        trig = self.contract["trigger"]
        rw = self.contract["reward_weights"]
        ho = self.contract["handover"]

        cur_cdist = self._max_centroid_dist(xy, alive)
        if scls == "opening_pre":
            geom_term = float(np.clip((self.prev_centroid_dist - cur_cdist) / 4.0, -0.5, 0.5))
            if cur_cdist <= float(trig["rally_radius"]):
                self.rally_hold += 1
            else:
                self.rally_hold = 0
        elif scls in ("role_specialist", "cross_role_parallel"):
            prev_sp = self._mean_min_ally_dist(self.prev_xy, self.p_mask, self.prev_alive)
            cur_sp = self._mean_min_ally_dist(xy, self.p_mask, alive)
            prev_clump_pen = max(0.0, 2.2 - prev_sp)
            cur_clump_pen = max(0.0, 2.2 - cur_sp)
            geom_term = float(np.clip((prev_clump_pen - cur_clump_pen) * 0.5, -0.3, 0.3))
        else:
            geom_term = 0.0

        shaping = (
            float(rw["w_spacing_or_rally"]) * geom_term
            + float(rw["w_focus_damage"]) * float(np.clip(step_en_dmg, 0.0, 2.0)) * 0.5
            - float(rw["w_survival_hp"]) * p_vit_loss * 1.5
        )
        self.cum_shaping_reward += shaping

        # Dynamically remove any newly fallen units from active masks for subsequent steps!
        self.p_mask = self.p_mask & alive
        self.s_mask = self.s_mask & alive
        self.b_mask = ~(self.p_mask | self.s_mask)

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
            allies_lost_in_window=int(self.allies_lost_in_window),
            spread_reduction=round((self.init_centroid_dist - cur_cdist) / max(1e-5, self.init_centroid_dist), 4),
            team_hp_drop=round(team_hp_drop, 6),
        )
        return float(shaping), win_done, info

    def _evaluate_local_success(self, cur_cdist: float, team_hp_drop: float, alive: np.ndarray) -> bool:
        scls = self.contract["skill_class"]
        if scls == "opening_pre":
            return (self.rally_hold >= 2 or cur_cdist <= float(self.contract["trigger"]["rally_radius"])) and (team_hp_drop <= 0.15) and (self.allies_lost_in_window == 0)
        if scls in ("role_specialist", "cross_role_parallel"):
            if self.primary_id is not None:
                return bool(alive[self.primary_id]) and (team_hp_drop <= 0.30) and (self.allies_lost_in_window == 0)
            p_alive_now = int((self.init_primary_mask & alive).sum())
            return (p_alive_now >= self.init_primary_alive) and (self.cum_tracked_enemy_dmg >= 0.25)
        return (self.cum_tracked_enemy_dmg >= 0.50) and (int(alive.sum()) >= 1)
