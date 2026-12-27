"""BiCoSkill V9 Local-Obs Atomic Primitives & Observable Physical Goal Vector `g_i` (12-dim).

Strict Information Boundary:
  - Uses ONLY official SMACv2 local observations `obs` + legal action masks `avail` (and team-visible
    ally coordinates/vitality from `obs` — ZERO hidden enemy state, ZERO privileged engine hooks!).
  - Provides:
      1. 6 minimal atomic local-obs primitives (`PRIMITIVE_SKILLS`) forming the 0-RL base floor so
         NO agent is ever uncontrolled without any monolithic combat backbone.
      2. `compute_agent_goal_features_v9`: 12-dim normalized physical goal vector `g_i` feeding
         `pi_theta(a_i | o_i, h_i, z_i, r_i, g_i)` for EVERY skill/role/goal assignment.
      3. `extract_live_team_state_v9`: strictly observable per-step team/phase features for the
         dynamic multi-group repeatable scheduler (`TeamSkillSchedulerV9`).
"""
from __future__ import annotations

from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np

from paper_coev.coev_options.options import extract_ally_xy_vit
from paper_coev.coev_v51.stage2_multirole import per_enemy_visibility_and_vitality
from paper_coev.coev_v5_loop.p2_multirole import _extract_unit_types
from paper_coev.coev_v61.contracts_v61 import opening_cell_from_label, opening_info_from_obs
from paper_coev.vec_env import get_obs_layout

GOAL_DIM_V9 = 12

ROLES_V9: Tuple[str, ...] = (
    "primary",
    "support",
    "frontline",
    "ranged_dps",
    "peel",
    "pursuit",
    "anchor",
    "regroup",
)
ROLE_TO_ID_V9: Dict[str, int] = {r: i for i, r in enumerate(ROLES_V9)}

GOAL_MODES_V9: Tuple[str, ...] = (
    "team_centroid",
    "ranged_anchor",
    "isolated_ally",
    "safe_retreat_vec",
    "flank_spread",
    "frontline_intercept",
    "weakest_enemy",
    "closest_threat",
    "enemy_splash_threat",
)

PRIMITIVE_SKILLS_V9: Tuple[str, ...] = (
    "prim_regroup_centroid",
    "prim_search_advance",
    "prim_focus_fire",
    "prim_kite_cooldown",
    "prim_frontline_screen",
    "prim_peel_retreat",
)

BASE_NEURAL_SKILLS_V9: Tuple[str, ...] = (
    "sk_regroup_form",      # slot 0
    "sk_focus_fire",        # slot 1
    "sk_kite_cooldown",     # slot 2
    "sk_antisplash_spread", # slot 3
    "sk_frontline_screen",  # slot 4
    "sk_peel_cover",        # slot 5
)

BASE_NEURAL_TO_PRIMITIVE: Dict[str, str] = {
    "sk_regroup_form": "prim_regroup_centroid",
    "sk_focus_fire": "prim_focus_fire",
    "sk_kite_cooldown": "prim_kite_cooldown",
    "sk_antisplash_spread": "prim_kite_cooldown",
    "sk_frontline_screen": "prim_frontline_screen",
    "sk_peel_cover": "prim_peel_retreat",
}

MAX_SKILL_SLOTS_V9 = 16


def _extract_visible_enemies_per_agent(obs: np.ndarray, race: str = "protoss") -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Return per-agent enemy arrays of shape [N, E]: (vis, dist, rel_x, rel_y, vit, is_colossus)."""
    n = int(obs.shape[0])
    lay = get_obs_layout(race, n)
    es, ef = int(lay["enemy_start"]), int(lay["enemy_feat"])
    n_en = (int(lay["ally_start"]) - es) // ef
    vis = np.zeros((n, n_en), dtype=bool)
    dist = np.ones((n, n_en), dtype=np.float32) * 2.0
    rx = np.zeros((n, n_en), dtype=np.float32)
    ry = np.zeros((n, n_en), dtype=np.float32)
    vit = np.zeros((n, n_en), dtype=np.float32)
    is_splash = np.zeros((n, n_en), dtype=bool)
    for j in range(n_en):
        blk = obs[:, es + j * ef : es + (j + 1) * ef]
        v = (blk[:, 0] > 0.0) | (blk[:, 1] > 0.0) | (blk[:, 4] > 0.0)
        vis[:, j] = v
        dist[:, j] = np.where(v, np.clip(blk[:, 1], 0.0, 2.0), 2.0)
        rx[:, j] = np.where(v, blk[:, 2], 0.0)
        ry[:, j] = np.where(v, blk[:, 3], 0.0)
        if ef >= 6:
            vit[:, j] = np.where(v, 0.5 * (blk[:, 4] + blk[:, 5]), 0.0)
        else:
            vit[:, j] = np.where(v, blk[:, 4], 0.0)
        # Protoss Colossus one-hot is the last unit-type bit (index 8 if ef>=9 else ef-1)
        if ef >= 9:
            is_splash[:, j] = v & (blk[:, 8] > 0.5)
    return vis, dist, rx, ry, vit, is_splash


def _best_move_action(avail_row: np.ndarray, dx: float, dy: float) -> int:
    """Choose legal directional move (2=N:+y, 3=S:-y, 4=E:+x, 5=W:-x) best aligned with (dx, dy)."""
    dirs = [(2, 0.0, 1.0), (3, 0.0, -1.0), (4, 1.0, 0.0), (5, -1.0, 0.0)]
    norm = float(np.hypot(dx, dy))
    if norm < 1e-5:
        if avail_row[1] > 0.5:
            return 1  # stop
        for a in (4, 2, 3, 5, 0):
            if a < len(avail_row) and avail_row[a] > 0.5:
                return a
        return int(np.argmax(avail_row))
    ux, uy = dx / norm, dy / norm
    best_a = -1
    best_sc = -1e9
    for a, vx, vy in dirs:
        if a < len(avail_row) and avail_row[a] > 0.5:
            sc = ux * vx + uy * vy
            if sc > best_sc:
                best_sc = sc
                best_a = a
    if best_a >= 0 and best_sc > -0.25:
        return best_a
    if avail_row[1] > 0.5:
        return 1
    return int(np.argmax(avail_row))


def extract_live_team_state_v9(
    obs: np.ndarray,
    avail: np.ndarray,
    *,
    step_idx: int,
    first_contact_step: Optional[int],
    opening_cell: str,
    race: str = "protoss",
) -> Dict[str, Any]:
    """Compute strictly observable live team state & phase for `TeamSkillSchedulerV9`."""
    n = int(obs.shape[0])
    xy, vit, alive_raw = extract_ally_xy_vit(obs, race)
    alive = np.asarray(alive_raw, dtype=bool)
    utypes = _extract_unit_types(obs, race)  # 0=stalker, 1=zealot, 2=colossus
    vis, dist, rx, ry, en_vit, is_splash = _extract_visible_enemies_per_agent(obs, race)
    en_any_vis = bool(np.any(vis))
    en_team_vis, en_team_vit = per_enemy_visibility_and_vitality(obs, race)
    n_en_vis = int(np.sum(en_team_vis))

    live_idx = np.where(alive)[0]
    alive_count = int(len(live_idx))
    if alive_count >= 2:
        pts = xy[live_idx]
        centroid = pts.mean(axis=0)
        dmat = np.linalg.norm(pts[:, None, :] - pts[None, :, :], axis=-1)
        np.fill_diagonal(dmat, np.inf)
        nn_dists = dmat.min(axis=1)
        live_spread = float(np.linalg.norm(pts - centroid, axis=1).max())
        min_ally_spacing = float(nn_dists.min())
        max_iso_pos = int(np.argmax(nn_dists))
        max_isolated_dist = float(nn_dists[max_iso_pos])
        isolated_ally_id: Optional[int] = int(live_idx[max_iso_pos]) if max_isolated_dist >= 4.0 else None
    else:
        centroid = xy[live_idx[0]] if alive_count == 1 else xy.mean(axis=0)
        live_spread = 0.0
        min_ally_spacing = 4.0
        max_isolated_dist = 0.0
        isolated_ally_id = None

    nearest_en_dist = np.min(dist, axis=1)  # [N]
    # Pressured ranged detection (lowest vit ranged with threat)
    pressured_cands: List[Tuple[int, float, float, int]] = []
    for i in live_idx:
        if int(utypes[i]) == 1:
            continue
        prio = 0 if int(utypes[i]) == 2 else 1
        pressured_cands.append((prio, float(vit[i]), float(nearest_en_dist[i]), int(i)))
    pressured_cands.sort()

    enemy_splash_visible = bool(np.any(is_splash))
    low_hp_enemy_visible = bool(any(bool(en_team_vis[j]) and 1e-4 < float(en_team_vit[j]) <= 0.40 for j in range(len(en_team_vis))))

    if first_contact_step is None:
        phase = "pre_contact"
    elif alive_count <= 3:
        phase = "endgame_low_count"
    elif (step_idx - first_contact_step) <= 14:
        phase = "first_contact"
    else:
        phase = "mid_battle"

    can_attack = np.any(avail[:, 6:] > 0.5, axis=1) & alive
    return dict(
        opening_cell=opening_cell,
        step_idx=int(step_idx),
        phase=phase,
        alive=alive,
        alive_count=alive_count,
        utypes=utypes,
        xy=xy,
        vit=vit,
        centroid=centroid,
        live_spread=live_spread,
        min_ally_spacing=min_ally_spacing,
        max_isolated_dist=max_isolated_dist,
        isolated_ally_id=isolated_ally_id,
        nearest_en_dist=nearest_en_dist,
        pressured_ranged_cands=pressured_cands,
        enemy_visible=en_any_vis,
        n_enemies_visible=n_en_vis,
        enemy_splash_visible=enemy_splash_visible,
        low_hp_enemy_visible=low_hp_enemy_visible,
        can_attack=can_attack,
        vis=vis,
        dist=dist,
        rx=rx,
        ry=ry,
        en_vit=en_vit,
        is_splash=is_splash,
    )


def _select_target_enemy_for_agent(
    i: int,
    avail_row: np.ndarray,
    goal_mode: str,
    vis_i: np.ndarray,
    dist_i: np.ndarray,
    en_vit_i: np.ndarray,
    is_splash_i: np.ndarray,
) -> Tuple[Optional[int], Optional[int]]:
    """Return (best_visible_enemy_slot, best_attackable_enemy_slot) for agent `i` under `goal_mode`."""
    n_en = len(vis_i)
    vis_js = [j for j in range(n_en) if bool(vis_i[j])]
    if not vis_js:
        return None, None

    def _score(j: int) -> Tuple[float, float, int]:
        if goal_mode == "enemy_splash_threat":
            return (0.0 if bool(is_splash_i[j]) else 1.0, float(en_vit_i[j]), j)
        if goal_mode in ("closest_threat", "frontline_intercept", "safe_retreat_vec"):
            return (float(dist_i[j]), float(en_vit_i[j]), j)
        # Default / weakest_enemy / flank_spread / team_centroid / ranged_anchor / isolated_ally
        return (float(en_vit_i[j]), float(dist_i[j]), j)

    vis_js.sort(key=_score)
    best_vis = vis_js[0]
    atk_js = [j for j in vis_js if (6 + j) < len(avail_row) and avail_row[6 + j] > 0.5]
    best_atk = atk_js[0] if atk_js else None
    return best_vis, best_atk


def compute_agent_goal_features_v9(
    obs: np.ndarray,
    avail: np.ndarray,
    goal_modes: Sequence[str],
    live_state: Optional[Dict[str, Any]] = None,
    *,
    last_enemy_dir: Optional[np.ndarray] = None,
    race: str = "protoss",
) -> Tuple[np.ndarray, List[Tuple[float, float]], List[Optional[int]], List[Optional[int]]]:
    """Compute strictly observable 12-dim physical goal vector `g_i` for every agent `i`.

    Returns:
      - `g`: float32 array `[n_agents, 12]`
      - `anchor_vecs`: list of `(dx, dy)` anchor direction per agent (used by primitive skills)
      - `best_vis_en`: list of preferred visible enemy slot per agent
      - `best_atk_en`: list of preferred attackable enemy slot per agent
    """
    n = int(obs.shape[0])
    st = live_state if live_state is not None else extract_live_team_state_v9(obs, avail, step_idx=0, first_contact_step=None, opening_cell="compact_balanced", race=race)
    xy = st["xy"]
    vit = st["vit"]
    alive = st["alive"]
    utypes = st["utypes"]
    centroid = st["centroid"]
    vis, dist, rx, ry, en_vit, is_splash = st["vis"], st["dist"], st["rx"], st["ry"], st["en_vit"], st["is_splash"]

    live_idx = np.where(alive)[0]
    ranged_idx = [int(i) for i in live_idx if int(utypes[i]) != 1]
    ranged_anchor = xy[ranged_idx].mean(axis=0) if ranged_idx else centroid
    healthy_idx = [int(i) for i in live_idx if float(vit[i]) >= 0.55]
    healthy_anchor = xy[healthy_idx].mean(axis=0) if healthy_idx else centroid
    iso_id = st["isolated_ally_id"]
    iso_xy = xy[iso_id] if (iso_id is not None and bool(alive[iso_id])) else centroid

    g = np.zeros((n, GOAL_DIM_V9), dtype=np.float32)
    anchor_vecs: List[Tuple[float, float]] = [(0.0, 0.0)] * n
    best_vis_list: List[Optional[int]] = [None] * n
    best_atk_list: List[Optional[int]] = [None] * n

    for i in range(n):
        if not bool(alive[i]):
            continue
        gm = str(goal_modes[i])
        bv, ba = _select_target_enemy_for_agent(i, avail[i], gm, vis[i], dist[i], en_vit[i], is_splash[i])
        best_vis_list[i] = bv
        best_atk_list[i] = ba

        # Nearest alive ally distance & separation vector
        others = [int(j) for j in live_idx if int(j) != i]
        if others:
            diffs = xy[others] - xy[i]
            odists = np.linalg.norm(diffs, axis=1)
            nn_k = int(np.argmin(odists))
            min_sp = float(odists[nn_k])
            away_ally = -(diffs[nn_k] / max(1e-4, min_sp))
        else:
            min_sp = 4.0
            away_ally = np.zeros(2, dtype=np.float32)

        # Nearest visible enemy vector (in obs frame: rx, ry point from agent to enemy)
        if np.any(vis[i]):
            ne_j = int(np.argmin(dist[i]))
            en_vec = np.array([float(rx[i, ne_j]), float(ry[i, ne_j])], dtype=np.float32)
            en_norm = float(np.linalg.norm(en_vec))
            en_unit = en_vec / max(1e-4, en_norm)
        else:
            en_vec = np.zeros(2, dtype=np.float32)
            en_unit = np.zeros(2, dtype=np.float32)

        # Compute spatial anchor vector (dx_a, dy_a) for `gm`
        if gm == "team_centroid":
            dv = centroid - xy[i]
        elif gm == "ranged_anchor":
            dv = ranged_anchor - xy[i]
        elif gm == "isolated_ally":
            dv = iso_xy - xy[i]
        elif gm == "safe_retreat_vec":
            cover_dir = healthy_anchor - xy[i]
            cn = float(np.linalg.norm(cover_dir))
            cover_u = (cover_dir / cn) if cn > 1e-4 else np.zeros(2, dtype=np.float32)
            dv = (-en_unit * 4.0) + (cover_u * 2.5)
        elif gm == "flank_spread":
            # Anti-splash spread away from nearest ally + slight step back if very close to enemy
            rep = away_ally * max(0.0, 2.6 - min_sp) * 2.0
            dv = rep - en_unit * (1.2 if np.any(vis[i]) and float(st["nearest_en_dist"][i]) < 0.45 else 0.0)
        elif gm == "frontline_intercept":
            if np.any(vis[i]):
                # Step toward enemy that is closest to our ranged anchor
                dv = en_unit * 4.0 + (ranged_anchor - xy[i]) * 0.2
            else:
                dv = (last_enemy_dir * 4.0) if last_enemy_dir is not None else (np.array([16.0, 16.0]) - xy[i])
        elif bv is not None:
            dv = np.array([float(rx[i, bv]) * 9.0, float(ry[i, bv]) * 9.0], dtype=np.float32)
        else:
            dv = (last_enemy_dir * 4.0) if last_enemy_dir is not None else (np.array([16.0, 16.0]) - xy[i])

        adist = float(np.linalg.norm(dv))
        anchor_vecs[i] = (float(dv[0]), float(dv[1]))
        g[i, 0] = float(np.clip(dv[0] / 12.0, -1.0, 1.0))
        g[i, 1] = float(np.clip(dv[1] / 12.0, -1.0, 1.0))
        g[i, 2] = float(np.clip(adist / 16.0, 0.0, 1.5))

        if bv is not None:
            g[i, 3] = float(np.clip(rx[i, bv], -1.0, 1.0))
            g[i, 4] = float(np.clip(ry[i, bv], -1.0, 1.0))
            g[i, 5] = float(np.clip(dist[i, bv], 0.0, 1.5))
            g[i, 6] = float(np.clip(en_vit[i, bv], 0.0, 1.0))
        else:
            g[i, 5] = 1.5

        g[i, 7] = float(np.clip(min_sp / 6.0, 0.0, 1.5))
        g[i, 8] = 1.0 if bool(np.any(avail[i, 6:] > 0.5)) else 0.0
        g[i, 9] = float(np.clip(vit[i], 0.0, 1.0))
        g[i, 10] = float(np.sum(vis[i] & (dist[i] <= 0.75))) / max(1, vis.shape[1])
        g[i, 11] = 0.0 if int(utypes[i]) == 1 else 1.0

    return g, anchor_vecs, best_vis_list, best_atk_list


def act_primitive_agent_v9(
    skill_id: str,
    i: int,
    avail_row: np.ndarray,
    anchor_vec: Tuple[float, float],
    best_vis_en: Optional[int],
    best_atk_en: Optional[int],
    live_state: Dict[str, Any],
) -> int:
    """Execute one minimal atomic local-obs primitive skill for alive agent `i`."""
    if not bool(live_state["alive"][i]):
        return 0 if avail_row[0] > 0.5 else int(np.argmax(avail_row))

    dx, dy = anchor_vec
    if skill_id == "prim_regroup_centroid":
        if np.hypot(dx, dy) > 1.2:
            return _best_move_action(avail_row, dx, dy)
        if best_atk_en is not None:
            return 6 + best_atk_en
        return _best_move_action(avail_row, dx, dy)

    if skill_id == "prim_search_advance":
        if best_atk_en is not None:
            return 6 + best_atk_en
        if best_vis_en is not None:
            return _best_move_action(avail_row, float(live_state["rx"][i, best_vis_en]), float(live_state["ry"][i, best_vis_en]))
        return _best_move_action(avail_row, dx, dy)

    if skill_id == "prim_focus_fire":
        if best_atk_en is not None:
            return 6 + best_atk_en
        if best_vis_en is not None:
            return _best_move_action(avail_row, float(live_state["rx"][i, best_vis_en]), float(live_state["ry"][i, best_vis_en]))
        return _best_move_action(avail_row, dx, dy)

    if skill_id == "prim_kite_cooldown":
        # Shoot if weapon ready & target attackable; kite / spread during cooldown!
        if best_atk_en is not None:
            return 6 + best_atk_en
        if np.any(live_state["vis"][i]) and float(live_state["nearest_en_dist"][i]) < 0.65:
            return _best_move_action(avail_row, dx, dy)
        if best_vis_en is not None:
            return _best_move_action(avail_row, float(live_state["rx"][i, best_vis_en]), float(live_state["ry"][i, best_vis_en]))
        return _best_move_action(avail_row, dx, dy)

    if skill_id == "prim_frontline_screen":
        if best_atk_en is not None:
            return 6 + best_atk_en
        if best_vis_en is not None:
            return _best_move_action(avail_row, float(live_state["rx"][i, best_vis_en]), float(live_state["ry"][i, best_vis_en]))
        return _best_move_action(avail_row, dx, dy)

    if skill_id == "prim_peel_retreat":
        # Retreat strongly while threat is close; shoot only when safe or unable to move away
        if np.any(live_state["vis"][i]) and float(live_state["nearest_en_dist"][i]) <= 0.62:
            mv = _best_move_action(avail_row, dx, dy)
            if mv in (2, 3, 4, 5):
                return mv
        if best_atk_en is not None:
            return 6 + best_atk_en
        return _best_move_action(avail_row, dx, dy)

    # Unknown primitive fallback -> legal focus
    if best_atk_en is not None:
        return 6 + best_atk_en
    return _best_move_action(avail_row, dx, dy)
