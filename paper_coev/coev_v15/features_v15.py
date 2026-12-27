"""BiCoSkill V15 Strictly Public State, Cooldown-Rhythm Features, Goal Vectors & Reactive K0 Primitives.

Key design guarantees:
  1. 100% strictly public SMACv2 observations (`obs`), legal actions (`avail`), and own command history ONLY.
     ZERO hidden enemy state, ZERO engine cooldown hooks.
  2. `compute_public_trunk_rhythm_v15`: 6-dim skill-agnostic temporal micro-rhythm vector fed into the
     shared Entity-Interaction Transformer + GRU so the recurrent trunk tracks weapon-cooldown timing
     smoothly WITHOUT any dependence on `z_i` (eliminating handover GRU shock!).
  3. `compute_skill_goal_vec_v15`: 14-dim skill/role-specific physical objective vector fed into the
     per-skill dual-head readout modules (`move` + `per-enemy attack`).
  4. 3 minimal reactive local-obs combat primitives (`PRIMITIVE_K0_SKILLS_V15`) used ONLY for the 20K
     reactive K0 initialization (`focus_fire`, `kite_cooldown`, `frontline_screen` — NO pre-contact muster,
     NO isolated rescue, NO coordinated peel+cover, so all multi-stage skills are genuinely discovered!).
"""
from __future__ import annotations

from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np

from paper_coev.coev_options.options import extract_ally_xy_vit
from paper_coev.coev_v51.stage2_multirole import per_enemy_visibility_and_vitality
from paper_coev.coev_v5_loop.p2_multirole import _extract_unit_types
from paper_coev.coev_v8.primitives_v8 import _best_move_action, _extract_visible_enemies_per_agent

TRUNK_RHYTHM_DIM_V15 = 6
GOAL_DIM_V15 = 14
MAX_SKILL_SLOTS_V15 = 16

ROLES_V15: Tuple[str, ...] = (
    "primary",
    "support",
    "frontline",
    "ranged_dps",
    "peel",
    "pursuit",
    "anchor",
    "regroup",
)
ROLE_TO_ID_V15: Dict[str, int] = {r: i for i, r in enumerate(ROLES_V15)}

GOAL_MODES_V15: Tuple[str, ...] = (
    "team_centroid",
    "ranged_anchor",
    "isolated_ally",
    "pressured_ally_cover",
    "safe_retreat_vec",
    "flank_spread",
    "frontline_intercept",
    "weakest_enemy",
    "shared_focus_enemy",
    "closest_threat",
    "enemy_splash_threat",
)

# True K0 contains ONLY 3 reactive local combat skills (NO pre-contact muster, NO rescue, NO peel+cover!)
K0_NEURAL_SKILLS_V15: Tuple[str, ...] = (
    "sk_focus_fire",        # slot 0
    "sk_kite_cooldown",     # slot 1
    "sk_frontline_screen",  # slot 2
)

PRIMITIVE_K0_SKILLS_V15: Tuple[str, ...] = (
    "prim_focus_fire",
    "prim_kite_cooldown",
    "prim_frontline_screen",
)

K0_TO_PRIMITIVE_V15: Dict[str, str] = {
    "sk_focus_fire": "prim_focus_fire",
    "sk_kite_cooldown": "prim_kite_cooldown",
    "sk_frontline_screen": "prim_frontline_screen",
}


def extract_live_state_v15(
    obs: np.ndarray,
    avail: np.ndarray,
    *,
    step_idx: int,
    first_contact_step: Optional[int],
    opening_cell: str,
    opening_diameter: float,
    steps_since_atk: np.ndarray,
    prev_vit_1: np.ndarray,
    prev_vit_3: np.ndarray,
    last_actions: np.ndarray,
    race: str = "protoss",
) -> Dict[str, Any]:
    """Extract strictly public per-step tactical state, stage-funnel flags, and micro-rhythm signals."""
    n = int(obs.shape[0])
    xy, vit, alive_raw = extract_ally_xy_vit(obs, race)
    alive = np.asarray(alive_raw, dtype=bool)
    utypes = _extract_unit_types(obs, race)  # 0=stalker, 1=zealot, 2=colossus
    vis, dist, rx, ry, en_vit, is_splash = _extract_visible_enemies_per_agent(obs, race)
    en_any_vis = bool(np.any(vis))
    en_team_vis, en_team_vit = per_enemy_visibility_and_vitality(obs, race)
    n_en_vis = int(np.sum(en_team_vis))
    n_en_slots = int(vis.shape[1])

    live_idx = np.where(alive)[0]
    alive_count = int(len(live_idx))
    nn_dists_full = np.full(n, 4.0, dtype=np.float32)
    centroid_dists_full = np.zeros(n, dtype=np.float32)
    if alive_count >= 2:
        pts = xy[live_idx]
        centroid = pts.mean(axis=0)
        dmat = np.linalg.norm(pts[:, None, :] - pts[None, :, :], axis=-1)
        np.fill_diagonal(dmat, np.inf)
        nn_dists = dmat.min(axis=1)
        c_dists = np.linalg.norm(pts - centroid, axis=1)
        for pos, ag in enumerate(live_idx):
            nn_dists_full[ag] = float(nn_dists[pos])
            centroid_dists_full[ag] = float(c_dists[pos])
        live_spread = float(c_dists.max())
        min_ally_spacing = float(nn_dists.min())
        max_iso_pos = int(np.argmax(nn_dists))
        max_isolated_dist = float(nn_dists[max_iso_pos])
        isolated_ally_id: Optional[int] = int(live_idx[max_iso_pos]) if max_isolated_dist >= 3.8 else None
    else:
        centroid = xy[live_idx[0]] if alive_count == 1 else xy.mean(axis=0)
        live_spread = 0.0
        min_ally_spacing = 4.0
        max_isolated_dist = 0.0
        isolated_ally_id = None

    nearest_en_dist = np.min(dist, axis=1)  # [N], 2.0 when none visible
    shoot_mat = (avail[:, 6 : 6 + n_en_slots] > 0.5) & alive[:, None]  # [N, E]
    can_attack = shoot_mat.any(axis=1)
    shooters_per_enemy = shoot_mat.sum(axis=0)  # [E]
    max_joint_shooters = int(shooters_per_enemy.max()) if n_en_slots > 0 else 0

    # Check if 3+2 split or >=3 joint focus exists right now (Stage F2 opportunity)
    sync_volley_ready = False
    split_3plus2_ready = False
    if alive_count >= 4 and max_joint_shooters >= 3:
        sync_volley_ready = True
        for j1 in range(n_en_slots):
            if shooters_per_enemy[j1] >= 3:
                g1 = set(np.where(shoot_mat[:, j1])[0].tolist())
                for j2 in range(n_en_slots):
                    if j2 != j1 and shooters_per_enemy[j2] >= 2:
                        rem = [u for u in np.where(shoot_mat[:, j2])[0].tolist() if u not in g1]
                        if len(rem) >= 2 or (len(rem) == 1 and len(g1) >= 4):
                            split_3plus2_ready = True
                            break
                if split_3plus2_ready:
                    break

    # Shared target peers per agent
    shared_mat = (shoot_mat.astype(np.int32) @ shoot_mat.astype(np.int32).T) > 0
    np.fill_diagonal(shared_mat, False)
    shared_peers = shared_mat.sum(axis=1).astype(np.float32)

    recent_loss_1 = np.where(alive, np.maximum(0.0, prev_vit_1 - vit), 0.0).astype(np.float32)
    recent_loss_3 = np.where(alive, np.maximum(0.0, prev_vit_3 - vit), 0.0).astype(np.float32)

    # Pressured unit candidates: BOTH pressured ranged AND heavily-focused frontline units!
    pressured_ranged_cands: List[Tuple[int, float, float, int]] = []
    pressured_any_cands: List[Tuple[float, float, int]] = []
    for i in live_idx:
        # Score combines low vitality, close enemy, and recent vitality drop
        eff_vit = float(vit[i]) - 0.8 * float(recent_loss_3[i])
        pressured_any_cands.append((eff_vit, float(nearest_en_dist[i]), int(i)))
        if int(utypes[i]) != 1:
            prio = 0 if int(utypes[i]) == 2 else 1
            pressured_ranged_cands.append((prio, eff_vit, float(nearest_en_dist[i]), int(i)))
    pressured_any_cands.sort()
    pressured_ranged_cands.sort()

    enemy_splash_visible = bool(np.any(is_splash))
    low_hp_enemy_visible = bool(
        any(bool(en_team_vis[j]) and 1e-4 < float(en_team_vit[j]) <= 0.42 for j in range(len(en_team_vis)))
    )

    team_vit_sum = float(vit[alive].sum()) if alive_count > 0 else 0.0
    vis_enemy_vit_sum = float(sum(float(en_team_vit[j]) for j in range(len(en_team_vis)) if bool(en_team_vis[j])))

    if first_contact_step is None and not en_any_vis:
        phase = "pre_contact"
    elif alive_count <= 3:
        phase = "endgame_low_count"
    elif first_contact_step is not None and (step_idx - first_contact_step) <= 12:
        phase = "first_contact"
    elif en_any_vis and first_contact_step is None:
        phase = "first_contact"
    else:
        phase = "mid_battle"

    # Prior attack command consensus per enemy slot
    atk_cmd_counts = np.zeros(n_en_slots, dtype=np.int32)
    for ag in live_idx:
        la_i = int(last_actions[ag])
        if 6 <= la_i < 6 + n_en_slots:
            atk_cmd_counts[la_i - 6] += 1

    return dict(
        opening_cell=opening_cell,
        opening_diameter=float(opening_diameter),
        step_idx=int(step_idx),
        contact_age=(int(step_idx - first_contact_step) if first_contact_step is not None else (-1 if not en_any_vis else 0)),
        phase=phase,
        alive=alive,
        alive_count=alive_count,
        utypes=utypes,
        xy=xy,
        vit=vit,
        centroid=centroid,
        nn_dists=nn_dists_full,
        centroid_dists=centroid_dists_full,
        live_spread=live_spread,
        min_ally_spacing=min_ally_spacing,
        max_isolated_dist=max_isolated_dist,
        isolated_ally_id=isolated_ally_id,
        nearest_en_dist=nearest_en_dist,
        pressured_ranged_cands=pressured_ranged_cands,
        pressured_any_cands=pressured_any_cands,
        enemy_visible=en_any_vis,
        n_enemies_visible=n_en_vis,
        enemy_splash_visible=enemy_splash_visible,
        low_hp_enemy_visible=low_hp_enemy_visible,
        can_attack=can_attack,
        shoot_mat=shoot_mat,
        shooters_per_enemy=shooters_per_enemy,
        max_joint_shooters=max_joint_shooters,
        sync_volley_ready=sync_volley_ready,
        split_3plus2_ready=split_3plus2_ready,
        shared_peers=shared_peers,
        steps_since_atk=steps_since_atk.copy(),
        recent_loss_1=recent_loss_1,
        recent_loss_3=recent_loss_3,
        atk_cmd_counts=atk_cmd_counts,
        team_vit_sum=team_vit_sum,
        vis_enemy_vit_sum=vis_enemy_vit_sum,
        en_team_vis=en_team_vis,
        en_team_vit=en_team_vit,
        vis=vis,
        dist=dist,
        rx=rx,
        ry=ry,
        en_vit=en_vit,
        is_splash=is_splash,
    )


def compute_public_trunk_rhythm_v15(st: Dict[str, Any]) -> np.ndarray:
    """Return [N, 6] strictly public, skill-agnostic micro-rhythm features for the shared perception trunk."""
    n = len(st["alive"])
    out = np.zeros((n, TRUNK_RHYTHM_DIM_V15), dtype=np.float32)
    for i in range(n):
        if not bool(st["alive"][i]):
            continue
        out[i, 0] = float(np.clip(st["steps_since_atk"][i] / 8.0, 0.0, 1.5))
        out[i, 1] = 1.0 if bool(st["can_attack"][i]) else 0.0
        out[i, 2] = float(np.clip(st["recent_loss_1"][i] * 3.0, 0.0, 1.5))
        out[i, 3] = float(np.clip(st["recent_loss_3"][i] * 2.0, 0.0, 1.5))
        out[i, 4] = float(np.clip(st["nn_dists"][i] / 8.0, 0.0, 1.5))
        out[i, 5] = float(np.clip(st["shared_peers"][i] / 4.0, 0.0, 1.0))
    return out


def select_target_enemy_v15(
    i: int,
    avail_row: np.ndarray,
    goal_mode: str,
    st: Dict[str, Any],
) -> Tuple[Optional[int], Optional[int]]:
    """Select `(best_visible_enemy_slot, best_attackable_enemy_slot)` for agent `i` under `goal_mode`."""
    vis_i = st["vis"][i]
    dist_i = st["dist"][i]
    en_vit_i = st["en_vit"][i]
    is_splash_i = st["is_splash"][i]
    joint = st["shooters_per_enemy"]
    cmd_c = st["atk_cmd_counts"]
    n_en = len(vis_i)
    vis_js = [j for j in range(n_en) if bool(vis_i[j])]
    if not vis_js:
        return None, None

    def _score(j: int) -> Tuple[float, float, int]:
        jv = float(joint[j])
        cv = float(cmd_c[j])
        hp = float(en_vit_i[j])
        ds = float(dist_i[j])
        if goal_mode == "enemy_splash_threat":
            return (0.0 if bool(is_splash_i[j]) else 1.0, hp - 0.12 * jv, j)
        if goal_mode == "shared_focus_enemy":
            # Prioritize targets reachable by >=2 teammates with lowest effective HP-per-shooter!
            eff = hp / max(1.0, jv + 0.35 * cv)
            return (0.0 if jv >= 2 else 1.0, eff, j)
        if goal_mode in ("closest_threat", "frontline_intercept", "pressured_ally_cover", "safe_retreat_vec"):
            return (ds, hp, j)
        # Default / weakest_enemy
        return (hp - 0.08 * jv, ds, j)

    vis_js.sort(key=_score)
    best_vis = vis_js[0]
    atk_js = [j for j in vis_js if (6 + j) < len(avail_row) and avail_row[6 + j] > 0.5]
    best_atk = atk_js[0] if atk_js else None
    return best_vis, best_atk


def compute_anchor_vec_v15(
    i: int,
    goal_mode: str,
    st: Dict[str, Any],
    protectee_id: Optional[int] = None,
) -> Tuple[float, float]:
    """Compute `(dx, dy)` in world coordinates toward the skill's assigned geometric objective."""
    xy = st["xy"]
    alive = st["alive"]
    ut = st["utypes"]
    own = xy[i]
    centroid = st["centroid"]

    if goal_mode == "ranged_anchor":
        r_idx = [k for k in range(len(alive)) if bool(alive[k]) and int(ut[k]) != 1]
        anc = xy[r_idx].mean(axis=0) if r_idx else centroid
        # Slight stagger: melee 1.1 units toward map center/front, ranged tight behind
        map_dir = 1.0 if float(centroid[0]) <= 16.0 else -1.0
        off_x = 1.0 * map_dir if int(ut[i]) == 1 else -0.5 * map_dir
        return float(anc[0] + off_x - own[0]), float(anc[1] - own[1])

    if goal_mode == "isolated_ally" and st["isolated_ally_id"] is not None:
        iso = int(st["isolated_ally_id"])
        if iso == i:
            return float(centroid[0] - own[0]), float(centroid[1] - own[1])
        mid = 0.55 * xy[iso] + 0.45 * centroid
        return float(mid[0] - own[0]), float(mid[1] - own[1])

    if goal_mode == "pressured_ally_cover":
        pid = protectee_id
        if pid is None and st["pressured_any_cands"]:
            pid = int(st["pressured_any_cands"][0][2])
        if pid is not None and bool(alive[pid]) and pid != i:
            p_xy = xy[pid]
            # Position slightly in front of the protectee toward nearest visible threat
            vis_js = [j for j in range(st["vis"].shape[1]) if bool(st["vis"][pid, j])]
            if vis_js:
                j0 = min(vis_js, key=lambda j: float(st["dist"][pid, j]))
                tx = p_xy[0] + float(st["rx"][pid, j0]) * 3.0
                ty = p_xy[1] + float(st["ry"][pid, j0]) * 3.0
                return float(tx - own[0]), float(ty - own[1])
            return float(p_xy[0] - own[0]), float(p_xy[1] - own[1])

    if goal_mode == "safe_retreat_vec":
        vis_js = [j for j in range(st["vis"].shape[1]) if bool(st["vis"][i, j])]
        if vis_js:
            j0 = min(vis_js, key=lambda j: float(st["dist"][i, j]))
            # Retreat away from closest threat and slightly toward healthy teammates' centroid
            away_x = -float(st["rx"][i, j0]) * 6.0 + 0.35 * float(centroid[0] - own[0])
            away_y = -float(st["ry"][i, j0]) * 6.0 + 0.35 * float(centroid[1] - own[1])
            return away_x, away_y
        return float(centroid[0] - own[0]), float(centroid[1] - own[1])

    if goal_mode == "flank_spread":
        # Push away from nearest ally if < 2.6 units apart to mitigate Colossus splash
        best_k = None
        best_d = 99.0
        for k in range(len(alive)):
            if k != i and bool(alive[k]):
                dk = float(np.hypot(xy[k, 0] - own[0], xy[k, 1] - own[1]))
                if dk < best_d:
                    best_d = dk
                    best_k = k
        if best_k is not None and best_d < 2.6:
            return float(own[0] - xy[best_k, 0]) * 2.5, float(own[1] - xy[best_k, 1]) * 2.5

    if goal_mode == "frontline_intercept":
        vis_js = [j for j in range(st["vis"].shape[1]) if bool(st["vis"][i, j])]
        if vis_js:
            j0 = min(vis_js, key=lambda j: float(st["dist"][i, j]))
            return float(st["rx"][i, j0]) * 8.0, float(st["ry"][i, j0]) * 8.0
        map_dir = 1.0 if float(centroid[0]) <= 16.0 else -1.0
        return 6.0 * map_dir, float(16.0 - own[1]) * 0.25

    return float(centroid[0] - own[0]), float(centroid[1] - own[1])


def compute_skill_goal_vec_v15(
    i: int,
    avail_row: np.ndarray,
    goal_mode: str,
    st: Dict[str, Any],
    protectee_id: Optional[int] = None,
) -> Tuple[np.ndarray, Tuple[float, float], Optional[int], Optional[int]]:
    """Return `(g_vec [14], anchor_dxdy, best_vis_enemy, best_atk_enemy)` for agent `i`."""
    g = np.zeros(GOAL_DIM_V15, dtype=np.float32)
    if not bool(st["alive"][i]):
        return g, (0.0, 0.0), None, None

    adx, ady = compute_anchor_vec_v15(i, goal_mode, st, protectee_id=protectee_id)
    adist = float(np.hypot(adx, ady))
    best_vis, best_atk = select_target_enemy_v15(i, avail_row, goal_mode, st)

    g[0] = float(np.clip(adx / 10.0, -1.5, 1.5))
    g[1] = float(np.clip(ady / 10.0, -1.5, 1.5))
    g[2] = float(np.clip(adist / 12.0, 0.0, 1.5))

    tgt_j = best_atk if best_atk is not None else best_vis
    if tgt_j is not None:
        g[3] = float(np.clip(st["rx"][i, tgt_j], -1.5, 1.5))
        g[4] = float(np.clip(st["ry"][i, tgt_j], -1.5, 1.5))
        g[5] = float(np.clip(st["dist"][i, tgt_j], 0.0, 2.0))
        g[6] = float(np.clip(st["en_vit"][i, tgt_j], 0.0, 1.0))
        g[7] = 1.0 if best_atk is not None else 0.0
        g[8] = float(np.clip(st["shooters_per_enemy"][tgt_j] / 5.0, 0.0, 1.0))

    pid = protectee_id
    if pid is not None and bool(st["alive"][pid]):
        g[9] = float(np.clip((st["xy"][pid, 0] - st["xy"][i, 0]) / 10.0, -1.5, 1.5))
        g[10] = float(np.clip((st["xy"][pid, 1] - st["xy"][i, 1]) / 10.0, -1.5, 1.5))
        g[11] = float(np.clip(st["vit"][pid], 0.0, 1.0))
    else:
        g[11] = float(np.clip(st["vit"][i], 0.0, 1.0))

    g[12] = float(np.clip(st["live_spread"] / 12.0, 0.0, 1.5))
    g[13] = float(np.clip((st["team_vit_sum"] - st["vis_enemy_vit_sum"]) / 4.0, -1.2, 1.2))
    return g, (adx, ady), best_vis, best_atk


def act_k0_primitive_v15(
    prim_id: str,
    i: int,
    avail_row: np.ndarray,
    anchor_dxdy: Tuple[float, float],
    best_vis: Optional[int],
    best_atk: Optional[int],
    st: Dict[str, Any],
) -> int:
    """Strictly reactive local-obs K0 primitive teacher (NO pre-contact muster, NO rescue, NO peel+cover!)."""
    if avail_row[0] > 0.5:
        return 0

    if prim_id == "prim_kite_cooldown":
        if best_atk is not None and (6 + best_atk) < len(avail_row) and avail_row[6 + best_atk] > 0.5:
            return int(6 + best_atk)
        # Step back briefly only right after firing (`steps_since_atk <= 2`) if enemy is close
        if best_vis is not None and int(st["steps_since_atk"][i]) <= 2 and float(st["dist"][i, best_vis]) < 0.62:
            return _best_move_action(avail_row, -float(st["rx"][i, best_vis]), -float(st["ry"][i, best_vis]))
        if best_vis is not None:
            return _best_move_action(avail_row, float(st["rx"][i, best_vis]), float(st["ry"][i, best_vis]))

    elif prim_id == "prim_frontline_screen":
        if best_atk is not None and (6 + best_atk) < len(avail_row) and avail_row[6 + best_atk] > 0.5:
            return int(6 + best_atk)
        if best_vis is not None:
            return _best_move_action(avail_row, float(st["rx"][i, best_vis]), float(st["ry"][i, best_vis]))

    else:  # prim_focus_fire
        if best_atk is not None and (6 + best_atk) < len(avail_row) and avail_row[6 + best_atk] > 0.5:
            return int(6 + best_atk)
        if best_vis is not None:
            return _best_move_action(avail_row, float(st["rx"][i, best_vis]), float(st["ry"][i, best_vis]))

    # Pre-contact naive advance straight toward enemy side of map (NO centroid regroup!)
    own_x, own_y = float(st["xy"][i, 0]), float(st["xy"][i, 1])
    target_x = 24.0 if float(st["centroid"][0]) <= 16.0 else 8.0
    return _best_move_action(avail_row, target_x - own_x, (16.0 - own_y) * 0.25)
