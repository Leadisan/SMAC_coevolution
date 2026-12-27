"""BiCoSkill V15 Trainer: True Reactive K0 + Dual-Phase Skill Mastery & Anchor-Distilled Co-Adaptation.

Budget & Architectural Guarantees:
  1. True Reactive K0 (`180,000` exact native steps = `20,000` reactive BC + `160,000` reactive PPO):
       - Trained ONLY on the 3 local reactive combat skills (`sk_focus_fire`, `sk_kite_cooldown`,
         `sk_frontline_screen`) — ZERO pre-contact muster, ZERO rescue, ZERO peel+cover given away!
       - Simultaneously trains matched `EntityTransformerV41ActorCritic` (`gen_bc_init.pt`) on the
         exact same 20,000 transitions for fair `GEN-EQ (600,000)` comparison.
  2. Dual-Phase Per-Round Skill RL (`140,000` exact native steps = `56,000` Phase A + `84,000` Phase B):
       - Phase A (`56,000` steps, `freeze_trunk=True`): Warm-copies `parent_skill_id -> new_skill_id`,
         samples target frontier cells (`focused_frac=0.65`), and optimizes ONLY `skill_heads[new_slot]`
         with monotonic anti-exploit role-aware shaping + native team reward (`max_frozen_drift == 0.0`!).
       - Phase B (`84,000` steps, `freeze_trunk=False`): Co-adapts the skill-agnostic recurrent trunk
         AND all allocated skill heads LIVE under `practice_program` (`100%` alive agent utilization!)
         with per-skill KL anchor distillation (`kl_old=0.020`, `kl_new=0.003`) to prevent forgetting!
"""
from __future__ import annotations

import math
import time
from collections import Counter
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np
import torch
import torch.nn.functional as F

from paper_coev.coev_v15.features_v15 import (
    GOAL_DIM_V15,
    K0_NEURAL_SKILLS_V15,
    K0_TO_PRIMITIVE_V15,
    ROLE_TO_ID_V15,
    TRUNK_RHYTHM_DIM_V15,
    act_k0_primitive_v15,
)
from paper_coev.coev_v15.policy_v15 import CleanTrunkMultiSkillPolicyV15, load_v15_policy
from paper_coev.coev_v15.scheduler_v15 import (
    TeamSkillSchedulerV15,
    default_k0_primitive_program_v15,
    default_k0_program_v15,
)
from paper_coev.coev_v41.networks_v41 import EntityTransformerV41ActorCritic, _huber_loss
from paper_coev.coev_v5.ledger_env import LedgerEnv
from paper_coev.coev_v5.protocol_v5 import sha
from paper_coev.coev_v61.contracts_v61 import CELLS, spec_matches_scope
from paper_coev.protocol import save_json
from paper_coev.vec_env import SMACv2EpisodeFactory


def _spec_matches_cells(spec: Dict[str, Any], target_cells: Sequence[str]) -> bool:
    if len(target_cells) >= len(CELLS):
        return True
    for c in target_cells:
        if spec_matches_scope(spec, str(c)):
            return True
    return False


class RoleAwareSubgoalShapingV15:
    """Strictly public, monotonic-enemy-vitality, weapon-cooldown-aware per-agent shaping tracker."""

    def __init__(self, n_envs: int):
        self.n_envs = int(n_envs)
        self.prev_vit: List[Optional[np.ndarray]] = [None] * self.n_envs
        self.prev_spread: List[float] = [0.0] * self.n_envs
        self.prev_iso_dist: List[float] = [0.0] * self.n_envs
        self.prev_spacing: List[float] = [4.0] * self.n_envs
        self.prev_en_dist: List[Optional[np.ndarray]] = [None] * self.n_envs
        self.en_min_vit: List[Optional[np.ndarray]] = [None] * self.n_envs
        self.en_killed_counted: List[Optional[np.ndarray]] = [None] * self.n_envs
        self.regroup_bonus_given: List[bool] = [False] * self.n_envs
        self.rescue_bonus_given: List[bool] = [False] * self.n_envs

    def reset_env(self, w: int, st0: Dict[str, Any]) -> None:
        n_en = len(st0["en_team_vit"])
        self.prev_vit[w] = st0["vit"].copy()
        self.prev_spread[w] = float(st0["live_spread"])
        self.prev_iso_dist[w] = float(st0["max_isolated_dist"])
        self.prev_spacing[w] = float(st0["min_ally_spacing"])
        self.prev_en_dist[w] = st0["nearest_en_dist"].copy()
        self.en_min_vit[w] = np.ones(n_en, dtype=np.float32)
        self.en_killed_counted[w] = np.zeros(n_en, dtype=bool)
        for j in range(n_en):
            if bool(st0["en_team_vis"][j]):
                self.en_min_vit[w][j] = min(1.0, float(st0["en_team_vit"][j]))
        self.regroup_bonus_given[w] = False
        self.rescue_bonus_given[w] = False

    def compute_step_shaping(
        self,
        w: int,
        nxt_st: Dict[str, Any],
        skill_ids: Sequence[str],
        roles: Sequence[str],
        archetype_by_skill: Dict[str, str],
    ) -> np.ndarray:
        """Return bounded `[N]` shaping reward in `[-0.25, +0.35]` BEFORE `shaping_scale` multiplication."""
        n_a = len(nxt_st["alive"])
        out = np.zeros(n_a, dtype=np.float32)
        if self.prev_vit[w] is None or self.en_min_vit[w] is None:
            self.reset_env(w, nxt_st)
            return out

        p_vit = self.prev_vit[w]
        c_vit = nxt_st["vit"]
        own_loss = np.maximum(0.0, p_vit - c_vit)
        team_loss = float(own_loss.sum())

        # Monotonic enemy vitality damage & verified kills (NEVER double-counts sight leave/re-entry!)
        en_min = self.en_min_vit[w]
        en_kc = self.en_killed_counted[w]
        assert en_min is not None and en_kc is not None
        en_dmg = 0.0
        splash_en_dmg = 0.0
        verified_kills = 0
        any_splash_slot = nxt_st["is_splash"].any(axis=0)
        for j in range(len(en_min)):
            if bool(nxt_st["en_team_vis"][j]):
                cur_v = float(nxt_st["en_team_vit"][j])
                if cur_v < float(en_min[j]):
                    d_v = float(en_min[j]) - cur_v
                    en_dmg += d_v
                    if bool(any_splash_slot[j]):
                        splash_en_dmg += d_v
                    en_min[j] = cur_v
                if cur_v <= 0.02 and (not bool(en_kc[j])) and float(en_min[j]) <= 0.02:
                    en_kc[j] = True
                    verified_kills += 1

        sp_delta = float(self.prev_spread[w] - float(nxt_st["live_spread"]))
        iso_delta = float(self.prev_iso_dist[w] - float(nxt_st["max_isolated_dist"]))
        sp_cap_prev = min(float(self.prev_spacing[w]), 2.5)
        sp_cap_cur = min(float(nxt_st["min_ally_spacing"]), 2.5)
        spacing_gain = sp_cap_cur - sp_cap_prev
        p_end = self.prev_en_dist[w] if self.prev_en_dist[w] is not None else nxt_st["nearest_en_dist"]
        c_end = nxt_st["nearest_en_dist"]
        ut = nxt_st["utypes"]
        ranged_loss = float(sum(float(own_loss[k]) for k in range(n_a) if int(ut[k]) != 1))

        regroup_hit = False
        if (not self.regroup_bonus_given[w]) and float(nxt_st["live_spread"]) <= 4.6 and int(nxt_st["alive_count"]) == n_a:
            regroup_hit = True
            self.regroup_bonus_given[w] = True

        rescue_hit = False
        if (not self.rescue_bonus_given[w]) and float(nxt_st["max_isolated_dist"]) < 3.4 and int(nxt_st["alive_count"]) == n_a:
            rescue_hit = True
            self.rescue_bonus_given[w] = True

        joint_mult = 1.0 + 0.22 * min(3, max(0, int(nxt_st["max_joint_shooters"]) - 1))

        for i in range(n_a):
            if not bool(nxt_st["alive"][i]):
                continue
            sid = skill_ids[i]
            arch = archetype_by_skill.get(sid, "synchronized_focus_burst")
            role = roles[i]
            cd_steps = int(nxt_st["steps_since_atk"][i])
            r_i = 0.0

            if arch == "regroup_and_form":
                r_i = 0.22 * sp_delta + 0.18 * iso_delta - 0.45 * team_loss + (0.25 if regroup_hit else 0.0)
            elif arch == "isolated_ally_rescue":
                r_i = 0.28 * iso_delta + 0.15 * sp_delta - 0.40 * team_loss + (0.25 if rescue_hit else 0.0)
            elif arch == "synchronized_focus_burst":
                r_i = 0.38 * en_dmg * joint_mult + 0.22 * verified_kills - 0.25 * float(own_loss[i])
            elif arch == "peel_and_cover_retreat":
                if role in ("peel", "ranged_dps"):
                    # Weapon-cooldown aware: ONLY reward stepping back during actual cooldown (1..2 steps post-shot)!
                    retreat_gain = max(0.0, float(c_end[i] - p_end[i])) if (1 <= cd_steps <= 2) else 0.0
                    r_i = 0.35 * retreat_gain + 0.28 * en_dmg - 0.45 * float(own_loss[i])
                else:
                    # Cover / intercept partner
                    r_i = 0.35 * en_dmg + 0.15 * verified_kills - 0.40 * ranged_loss
            elif arch == "cooldown_kite_tempo":
                retreat_gain = max(0.0, float(c_end[i] - p_end[i])) if (1 <= cd_steps <= 2 and float(p_end[i]) < 0.68) else 0.0
                r_i = 0.30 * retreat_gain + 0.35 * en_dmg - 0.30 * float(own_loss[i])
            elif arch == "antisplash_flank_spread":
                sp_bonus = 0.30 * spacing_gain if bool(nxt_st["enemy_splash_visible"]) else 0.0
                r_i = sp_bonus + 0.35 * (en_dmg + 0.5 * splash_en_dmg) - 0.30 * float(own_loss[i])
            elif arch == "frontline_screen_division":
                r_i = 0.35 * en_dmg - 0.35 * ranged_loss
            else:  # endgame_pursuit_and_hold
                r_i = 0.42 * en_dmg + 0.28 * verified_kills - 0.35 * team_loss

            out[i] = float(np.clip(r_i, -0.25, 0.35))

        self.prev_vit[w] = c_vit.copy()
        self.prev_spread[w] = float(nxt_st["live_spread"])
        self.prev_iso_dist[w] = float(nxt_st["max_isolated_dist"])
        self.prev_spacing[w] = float(nxt_st["min_ally_spacing"])
        self.prev_en_dist[w] = c_end.copy()
        return out


def collect_k0_demos_and_bc_v15(
    vec: LedgerEnv,
    save_dir: Path,
    *,
    demo_steps: int = 20_000,
    bc_epochs: int = 12,
    batch_seqs: int = 48,
    chunk_len: int = 16,
    seed: int = 8100100,
    device: torch.device = torch.device("cuda"),
    race: str = "protoss",
    n_units: int = 5,
) -> Dict[str, Any]:
    """Collect exact `demo_steps` from the 3 strictly reactive K0 primitives -> train V15 BC & matched GEN BC."""
    torch.manual_seed(seed)
    np.random.seed(seed % (2**32 - 1))
    save_dir.mkdir(parents=True, exist_ok=True)
    t0 = time.monotonic()

    n_envs, n_a, n_act = vec.n_envs, vec.n_agents, vec.n_actions
    obs_dim, state_dim = vec.obs_shape, vec.state_shape
    if demo_steps % n_envs != 0:
        raise ValueError(f"demo_steps ({demo_steps}) must be divisible by n_envs ({n_envs})")

    prim_prog = default_k0_primitive_program_v15()
    prim_to_slot = {K0_TO_PRIMITIVE_V15[sid]: idx for idx, sid in enumerate(K0_NEURAL_SKILLS_V15)}
    sched = TeamSkillSchedulerV15(prim_prog, {}, None, n_envs, device, race=race, record_step_digest=False)

    factories = [SMACv2EpisodeFactory(race=race, regime="in_dist", n_units=n_units, seed=seed + 1009 * (w + 1)) for w in range(n_envs)]
    obs_np = np.zeros((n_envs, n_a, obs_dim), dtype=np.float32)
    av_np = np.zeros((n_envs, n_a, n_act), dtype=np.float32)
    la_np = np.zeros((n_envs, n_a, n_act), dtype=np.float32)

    for w in range(n_envs):
        vec.parents[w].send(("reset", factories[w].next_spec()))
    for w in range(n_envs):
        o, _s, a, _ = vec.parents[w].recv()
        obs_np[w], av_np[w] = o, a
        la_np[w].fill(0.0)
        sched.reset_env(w, obs=o, avail=a)

    n_t = demo_steps // n_envs
    B = n_envs * n_a

    buf_obs = np.zeros((n_t, B, obs_dim), dtype=np.float32)
    buf_av = np.zeros((n_t, B, n_act), dtype=np.float32)
    buf_la = np.zeros((n_t, B, n_act), dtype=np.float32)
    buf_rh = np.zeros((n_t, B, TRUNK_RHYTHM_DIM_V15), dtype=np.float32)
    buf_z = np.zeros((n_t, B), dtype=np.int64)
    buf_r = np.zeros((n_t, B), dtype=np.int64)
    buf_g = np.zeros((n_t, B, GOAL_DIM_V15), dtype=np.float32)
    buf_act = np.zeros((n_t, B), dtype=np.int64)
    buf_alive = np.zeros((n_t, B), dtype=np.float32)
    buf_mask = np.ones((n_t, B), dtype=np.float32)

    prev_done = np.zeros(n_envs, dtype=bool)
    skill_demo_counts: Counter = Counter()
    demo_wins, demo_eps = 0, 0

    for t in range(n_t):
        buf_mask[t] = np.repeat((~prev_done).astype(np.float32), n_a)
        exec_list: List[List[int]] = []
        rh_3d = np.zeros((n_envs, n_a, TRUNK_RHYTHM_DIM_V15), dtype=np.float32)
        z_2d = np.zeros((n_envs, n_a), dtype=np.int64)
        r_2d = np.zeros((n_envs, n_a), dtype=np.int64)
        g_3d = np.zeros((n_envs, n_a, GOAL_DIM_V15), dtype=np.float32)
        act_2d = np.zeros((n_envs, n_a), dtype=np.int64)
        al_2d = np.zeros((n_envs, n_a), dtype=np.float32)

        for w in range(n_envs):
            st, rh, sids, roles, _gms, g_vec, anchor_vecs, best_vis, best_atk = sched.plan_step_assignments(
                w, obs_np[w], av_np[w], advance_counters=True
            )
            al_2d[w] = st["alive"].astype(np.float32)
            rh_3d[w] = rh
            g_3d[w] = g_vec
            row = np.zeros(n_a, dtype=np.int64)
            for ag in range(n_a):
                psid = sids[ag]
                z_2d[w, ag] = int(prim_to_slot[psid])
                r_2d[w, ag] = int(ROLE_TO_ID_V15.get(roles[ag], 0))
                if bool(st["alive"][ag]):
                    skill_demo_counts[psid] += 1
                ai = act_k0_primitive_v15(psid, ag, av_np[w, ag], anchor_vecs[ag], best_vis[ag], best_atk[ag], st)
                if av_np[w, ag, ai] < 0.5:
                    ai = int(np.argmax(av_np[w, ag]))
                row[ag] = ai
            act_2d[w] = row
            sched.record_executed_actions(w, row)
            exec_list.append([int(x) for x in row])

        buf_obs[t] = obs_np.reshape(B, obs_dim)
        buf_av[t] = av_np.reshape(B, n_act)
        buf_la[t] = la_np.reshape(B, n_act)
        buf_rh[t] = rh_3d.reshape(B, TRUNK_RHYTHM_DIM_V15)
        buf_z[t] = z_2d.reshape(B)
        buf_r[t] = r_2d.reshape(B)
        buf_g[t] = g_3d.reshape(B, GOAL_DIM_V15)
        buf_act[t] = act_2d.reshape(B)
        buf_alive[t] = al_2d.reshape(B)

        la_np.fill(0.0)
        for w in range(n_envs):
            for ag in range(n_a):
                la_np[w, ag, int(act_2d[w, ag])] = 1.0

        with vec.column("demo"):
            for w in range(n_envs):
                vec.parents[w].send(("step", exec_list[w]))
            step_res = [c.recv() for c in vec.parents]

        done_step = np.zeros(n_envs, dtype=bool)
        need_reset: List[int] = []
        for w, (o, _s, a, _r, done, info) in enumerate(step_res):
            if done:
                done_step[w] = True
                demo_eps += 1
                demo_wins += int(bool(info.get("battle_won", False)))
                need_reset.append(w)
            else:
                obs_np[w], av_np[w] = o, a

        if need_reset:
            for w in need_reset:
                vec.parents[w].send(("reset", factories[w].next_spec()))
            for w in need_reset:
                o, _s, a, _ = vec.parents[w].recv()
                obs_np[w], av_np[w] = o, a
                la_np[w].fill(0.0)
                sched.reset_env(w, obs=o, avail=a)
        prev_done = done_step

    use_chunk = math.gcd(int(chunk_len), n_t)
    if use_chunk < 4 and n_t >= 16:
        n_c = n_t // int(chunk_len)
        use_chunk = int(chunk_len)
    else:
        n_c = n_t // use_chunk
    T_use = n_c * use_chunk

    def _chunk(arr: np.ndarray) -> torch.Tensor:
        tail = arr.shape[2:]
        x = arr[:T_use].reshape(n_c, use_chunk, B, *tail).transpose(1, 0, 2, *range(3, 3 + len(tail)))
        return torch.as_tensor(x.reshape(use_chunk, n_c * B, *tail))

    c_obs = _chunk(buf_obs).float()
    c_av = _chunk(buf_av).float()
    c_la = _chunk(buf_la).float()
    c_rh = _chunk(buf_rh).float()
    c_z = _chunk(buf_z).long()
    c_r = _chunk(buf_r).long()
    c_g = _chunk(buf_g).float()
    c_act = _chunk(buf_act).long()
    c_al = _chunk(buf_alive).float()
    c_m = _chunk(buf_mask).float()
    N_seq = c_obs.shape[1]

    # 1. Train `CleanTrunkMultiSkillPolicyV15` BC Init
    v15_model = CleanTrunkMultiSkillPolicyV15(obs_dim, state_dim, n_act, n_a, race=race).to(device)
    v15_model.train()
    opt_v15 = torch.optim.AdamW(v15_model.parameters(), lr=7e-4, weight_decay=1e-4)
    H = v15_model.hidden_dim
    v15_acc = 0.0
    for ep in range(1, bc_epochs + 1):
        lr_cur = 7e-4 + (ep - 1) / max(1, bc_epochs - 1) * (1.2e-4 - 7e-4)
        for pg in opt_v15.param_groups:
            pg["lr"] = lr_cur
        perm = torch.randperm(N_seq)
        tot_ok = tot_n = 0.0
        for s0 in range(0, N_seq, batch_seqs):
            idx = perm[s0 : s0 + batch_seqs]
            k = len(idx)
            bo = c_obs[:, idx].to(device)
            bav = c_av[:, idx].to(device)
            bla = c_la[:, idx].to(device)
            brh = c_rh[:, idx].to(device)
            bz = c_z[:, idx].to(device)
            br = c_r[:, idx].to(device)
            bg = c_g[:, idx].to(device)
            ba = c_act[:, idx].to(device)
            bal = c_al[:, idx].to(device)
            bm = c_m[:, idx].to(device).unsqueeze(-1)
            h0 = torch.zeros(1, k, H, device=device)
            logits, _ = v15_model.forward_sequence(bo, bla, brh, bz, br, bg, h0, bm)
            ml = logits.masked_fill(bav < 0.5, -1e9)
            loss_all = F.cross_entropy(ml.reshape(-1, n_act), ba.reshape(-1), reduction="none", label_smoothing=0.06)
            ce_loss = (loss_all * bal.reshape(-1)).sum() / bal.sum().clamp_min(1.0)
            leg_m = (bav > 0.5).float() * bal.unsqueeze(-1)
            logit_reg = ((logits.pow(2) * leg_m).sum() / leg_m.sum().clamp_min(1.0)) * 5e-4
            loss = ce_loss + logit_reg
            opt_v15.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(v15_model.parameters(), 1.0)
            opt_v15.step()
            with torch.no_grad():
                pred = ml.argmax(dim=-1)
                tot_ok += float(((pred == ba).float() * bal).sum().item())
                tot_n += float(bal.sum().item())
        v15_acc = tot_ok / max(1.0, tot_n)

    v15_ckpt = save_dir / "v15_bc_init.pt"
    v15_model.save(v15_ckpt, metadata=dict(stage="v15_bc_init_reactive", demo_steps=demo_steps, bc_acc=round(v15_acc, 4)))

    # 2. Train Matched `EntityTransformerV41ActorCritic` on IDENTICAL 20K reactive demos for fair `GEN-EQ`!
    gen_model = EntityTransformerV41ActorCritic(obs_dim, state_dim, n_act, n_a, race=race).to(device)
    gen_model.train()
    opt_g = torch.optim.AdamW(gen_model.parameters(), lr=7e-4, weight_decay=1e-4)
    ids_dummy = torch.zeros((use_chunk, batch_seqs, n_a), device=device)
    g_acc = 0.0
    for ep in range(1, bc_epochs + 1):
        lr_cur = 7e-4 + (ep - 1) / max(1, bc_epochs - 1) * (1.2e-4 - 7e-4)
        for pg in opt_g.param_groups:
            pg["lr"] = lr_cur
        perm = torch.randperm(N_seq)
        tot_ok = tot_n = 0.0
        for s0 in range(0, N_seq, batch_seqs):
            idx = perm[s0 : s0 + batch_seqs]
            k = len(idx)
            bo = c_obs[:, idx].to(device)
            bav = c_av[:, idx].to(device)
            bla = c_la[:, idx].to(device)
            ba = c_act[:, idx].to(device)
            bal = c_al[:, idx].to(device)
            bm = c_m[:, idx].to(device).unsqueeze(-1)
            bids = ids_dummy[:, :k]
            h0 = torch.zeros(1, k, gen_model.hidden_dim, device=device)
            a_in = gen_model.build_actor_input(bo, bla, bids)
            logits, _ = gen_model._encode_actor(a_in, h0, bm)
            ml = logits.masked_fill(bav < 0.5, -1e9)
            loss_all = F.cross_entropy(ml.reshape(-1, n_act), ba.reshape(-1), reduction="none", label_smoothing=0.06)
            ce_loss = (loss_all * bal.reshape(-1)).sum() / bal.sum().clamp_min(1.0)
            leg_m = (bav > 0.5).float() * bal.unsqueeze(-1)
            logit_reg = ((logits.pow(2) * leg_m).sum() / leg_m.sum().clamp_min(1.0)) * 5e-4
            loss = ce_loss + logit_reg
            opt_g.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(gen_model.parameters(), 1.0)
            opt_g.step()
            with torch.no_grad():
                pred = ml.argmax(dim=-1)
                tot_ok += float(((pred == ba).float() * bal).sum().item())
                tot_n += float(bal.sum().item())
        g_acc = tot_ok / max(1.0, tot_n)

    gen_ckpt = save_dir / "gen_bc_init.pt"
    gen_model.save(gen_ckpt, metadata=dict(stage="gen_bc_init_reactive_20k", demo_steps=demo_steps, bc_acc=round(g_acc, 4)))

    rec = dict(
        demo_steps=int(demo_steps),
        demo_episodes=int(demo_eps),
        demo_primitive_wr=round(demo_wins / max(1, demo_eps), 4),
        skill_demo_counts=dict(skill_demo_counts),
        v15_bc_ckpt=str(v15_ckpt),
        v15_bc_sha=sha(v15_ckpt),
        v15_bc_acc=round(v15_acc, 4),
        gen_bc_ckpt=str(gen_ckpt),
        gen_bc_sha=sha(gen_ckpt),
        gen_bc_acc=round(g_acc, 4),
        wall_clock_sec=round(time.monotonic() - t0, 1),
    )
    save_json(save_dir / "bc_receipt.json", rec)
    print(
        f"[V15 BC INIT] steps={demo_steps:,} prim_wr={rec['demo_primitive_wr']*100:.1f}% | "
        f"v15_bc_acc={v15_acc*100:.1f}% | gen_bc_acc={g_acc*100:.1f}% ({rec['wall_clock_sec']}s)",
        flush=True,
    )
    return rec


def train_multi_skill_ppo_v15(
    vec: LedgerEnv,
    init_ckpt: Path,
    program: Dict[str, Any],
    skill_to_slot: Dict[str, int],
    trainable_skill_ids: Sequence[str],
    archetype_by_skill: Dict[str, str],
    save_dir: Path,
    tag: str,
    *,
    freeze_trunk: bool = False,
    warm_copy_from: Optional[Tuple[str, str]] = None,
    kl_by_skill_id: Optional[Dict[str, float]] = None,
    target_cells: Sequence[str] = CELLS,
    focused_frac: float = 0.0,
    total_env_steps: int = 84_000,
    rollout_len: int = 80,
    chunk_len: int = 16,
    ppo_epochs: int = 4,
    num_mini_batch: int = 2,
    actor_lr: float = 1.6e-4,
    actor_lr_end: float = 4.0e-5,
    critic_lr: float = 4.5e-4,
    critic_lr_end: float = 1.2e-4,
    clip_eps: float = 0.15,
    entropy_coef_start: float = 0.004,
    entropy_coef_end: float = 0.0008,
    target_kl: float = 0.030,
    gamma: float = 0.99,
    gae_lambda: float = 0.95,
    shaping_scale: float = 0.05,
    warmup_critic_updates: int = 1,
    ledger_column: str = "skill_train",
    seed: int = 8100200,
    device: torch.device = torch.device("cuda"),
    race: str = "protoss",
    n_units: int = 5,
) -> Dict[str, Any]:
    """Exact-budget recurrent CleanTrunk multi-skill MAPPO with mathematical 0-drift Phase A & KL-anchored Phase B."""
    torch.manual_seed(seed)
    np.random.seed(seed % (2**32 - 1))
    save_dir.mkdir(parents=True, exist_ok=True)
    t0 = time.monotonic()

    n_envs, n_a, n_act = vec.n_envs, vec.n_agents, vec.n_actions
    if total_env_steps % n_envs != 0:
        raise ValueError(f"total_env_steps ({total_env_steps}) must be divisible by n_envs ({n_envs})")

    model, _ = load_v15_policy(init_ckpt, device)
    if warm_copy_from is not None:
        src_sid, dst_sid = warm_copy_from
        model.warm_copy_skill_slot(int(skill_to_slot[src_sid]), int(skill_to_slot[dst_sid]))
    model.train()

    use_kl = bool(kl_by_skill_id and any(float(v) > 0.0 for v in kl_by_skill_id.values()))
    ref_model: Optional[CleanTrunkMultiSkillPolicyV15] = None
    slot_kl_vec = torch.zeros(model.max_skills, dtype=torch.float32, device=device)
    if use_kl and kl_by_skill_id is not None:
        ref_model, _ = load_v15_policy(init_ckpt, device)
        if warm_copy_from is not None:
            src_sid, dst_sid = warm_copy_from
            ref_model.warm_copy_skill_slot(int(skill_to_slot[src_sid]), int(skill_to_slot[dst_sid]))
        ref_model.eval()
        for p in ref_model.parameters():
            p.requires_grad_(False)
        for sid, kv in kl_by_skill_id.items():
            if sid in skill_to_slot:
                slot_kl_vec[int(skill_to_slot[sid])] = float(kv)

    trainable_slots = sorted(set(int(skill_to_slot[s]) for s in trainable_skill_ids))
    frozen_slots = [s for s in range(model.max_skills) if s not in trainable_slots]
    actor_params, critic_params = model.configure_trainable(
        trainable_slots, freeze_trunk=freeze_trunk, train_critic=True
    )
    opt = torch.optim.Adam(
        [{"params": actor_params, "lr": actor_lr}, {"params": critic_params, "lr": critic_lr}],
        eps=1e-5,
    )

    # Snapshot frozen modules for mathematical 0.0 drift verification!
    frozen_head_snap = {
        s: [p.detach().clone() for p in model.skill_heads[s].parameters()] for s in frozen_slots
    }
    frozen_trunk_snap = (
        [model.type_emb.detach().clone()]
        + [p.detach().clone() for m in model.trunk_and_cond_modules() for p in m.parameters()]
        if freeze_trunk
        else []
    )

    obs_dim, state_dim = vec.obs_shape, vec.state_shape
    B = n_envs * n_a
    H = model.hidden_dim
    ids_flat = torch.eye(n_a, device=device).unsqueeze(0).expand(n_envs, n_a, n_a).reshape(B, n_a)
    n_updates = max(1, (total_env_steps + rollout_len * n_envs - 1) // (rollout_len * n_envs))

    n_focused = int(round(n_envs * float(focused_frac))) if len(target_cells) < len(CELLS) else 0
    factories = [SMACv2EpisodeFactory(race=race, regime="in_dist", n_units=n_units, seed=seed + 1307 * (w + 1)) for w in range(n_envs)]

    def _next_spec(w: int) -> Dict[str, Any]:
        if w < n_focused:
            for _ in range(100):
                sp = factories[w].next_spec()
                if _spec_matches_cells(sp, target_cells):
                    return sp
        return factories[w].next_spec()

    sched = TeamSkillSchedulerV15(program, skill_to_slot, None, n_envs, device, race=race, record_step_digest=False)
    rew_tracker = RoleAwareSubgoalShapingV15(n_envs)

    obs_np = np.zeros((n_envs, n_a, obs_dim), dtype=np.float32)
    st_np = np.zeros((n_envs, state_dim), dtype=np.float32)
    av_np = np.zeros((n_envs, n_a, n_act), dtype=np.float32)
    h_a = torch.zeros(1, B, H, device=device)
    h_c = torch.zeros(1, B, H, device=device)
    la = torch.zeros(B, n_act, device=device)

    def _reset_w(w: int, o: np.ndarray, s: np.ndarray, a: np.ndarray) -> None:
        obs_np[w], st_np[w], av_np[w] = o, s, a
        s_i, e_i = w * n_a, (w + 1) * n_a
        h_a[:, s_i:e_i].zero_()
        h_c[:, s_i:e_i].zero_()
        la[s_i:e_i].zero_()
        sched.reset_env(w, obs=o, avail=a)
        st0 = sched.plan_step_assignments(w, o, a, advance_counters=False)[0]
        rew_tracker.reset_env(w, st0)

    for w in range(n_envs):
        vec.parents[w].send(("reset", _next_spec(w)))
    for w in range(n_envs):
        o, s, a, _ = vec.parents[w].recv()
        _reset_w(w, o, s, a)

    trainable_slot_set = set(trainable_slots)
    total_native_steps = 0
    actor_updates = 0
    skill_steps_total: Counter = Counter()
    trainable_agent_steps_total = 0
    parallel_steps_total = 0
    recent_wins: List[int] = []
    history: List[Dict[str, Any]] = []

    for upd in range(1, n_updates + 10):
        rem = total_env_steps - total_native_steps
        if rem <= 0:
            break
        cur_T = min(rollout_len, rem // n_envs)
        if cur_T <= 0:
            break

        cur_chunk = math.gcd(int(chunk_len), cur_T)
        progress = min(1.0, total_native_steps / max(1, total_env_steps))
        cos_f = 0.5 * (1.0 + math.cos(math.pi * progress))
        opt.param_groups[0]["lr"] = actor_lr_end + (actor_lr - actor_lr_end) * cos_f
        opt.param_groups[1]["lr"] = critic_lr_end + (critic_lr - critic_lr_end) * cos_f
        cur_ent = entropy_coef_end + (entropy_coef_start - entropy_coef_end) * cos_f

        b_obs = np.zeros((cur_T, B, obs_dim), dtype=np.float32)
        b_st = np.zeros((cur_T, B, state_dim), dtype=np.float32)
        b_av = np.zeros((cur_T, B, n_act), dtype=np.float32)
        b_la = np.zeros((cur_T, B, n_act), dtype=np.float32)
        b_rh = np.zeros((cur_T, B, TRUNK_RHYTHM_DIM_V15), dtype=np.float32)
        b_z = np.zeros((cur_T, B), dtype=np.int64)
        b_r = np.zeros((cur_T, B), dtype=np.int64)
        b_g = np.zeros((cur_T, B, GOAL_DIM_V15), dtype=np.float32)
        b_tm = np.zeros((cur_T, B), dtype=np.float32)
        b_am = np.zeros((cur_T, B), dtype=np.float32)
        b_act = np.zeros((cur_T, B), dtype=np.int64)
        b_logp = np.zeros((cur_T, B), dtype=np.float32)
        b_val = np.zeros((cur_T, B), dtype=np.float32)
        b_rew = np.zeros((cur_T, B), dtype=np.float32)
        b_mask = np.ones((cur_T, B), dtype=np.float32)
        b_ha = np.zeros((cur_T, B, H), dtype=np.float32)
        b_hc = np.zeros((cur_T, B, H), dtype=np.float32)

        prev_done = np.zeros(n_envs, dtype=bool)
        model.eval()

        for t in range(cur_T):
            b_ha[t] = h_a.squeeze(0).cpu().numpy()
            b_hc[t] = h_c.squeeze(0).cpu().numpy()
            rh_3d = np.zeros((n_envs, n_a, TRUNK_RHYTHM_DIM_V15), dtype=np.float32)
            z_2d = np.zeros((n_envs, n_a), dtype=np.int64)
            r_2d = np.zeros((n_envs, n_a), dtype=np.int64)
            g_3d = np.zeros((n_envs, n_a, GOAL_DIM_V15), dtype=np.float32)
            tm_2d = np.zeros((n_envs, n_a), dtype=np.float32)
            am_2d = np.zeros((n_envs, n_a), dtype=np.float32)
            sids_per_w: List[List[str]] = []
            roles_per_w: List[List[str]] = []

            for w in range(n_envs):
                st, rh, sids, roles, _gms, g_vec, *_rest = sched.plan_step_assignments(
                    w, obs_np[w], av_np[w], advance_counters=True
                )
                sids_per_w.append(sids)
                roles_per_w.append(roles)
                alive_b = st["alive"]
                am_2d[w] = alive_b.astype(np.float32)
                rh_3d[w] = rh
                g_3d[w] = g_vec
                active_set = set()
                for ag in range(n_a):
                    sid = sids[ag]
                    sl = int(skill_to_slot[sid])
                    z_2d[w, ag] = sl
                    r_2d[w, ag] = int(ROLE_TO_ID_V15.get(roles[ag], 0))
                    if bool(alive_b[ag]):
                        active_set.add(sid)
                        skill_steps_total[sid] += 1
                        if sl in trainable_slot_set:
                            tm_2d[w, ag] = 1.0
                            trainable_agent_steps_total += 1
                if len(active_set) >= 2:
                    parallel_steps_total += 1

            st_exp = np.broadcast_to(st_np[:, None, :], (n_envs, n_a, state_dim)).reshape(B, state_dim)
            obs_f = obs_np.reshape(B, obs_dim)
            av_f = av_np.reshape(B, n_act)
            rh_f = rh_3d.reshape(B, TRUNK_RHYTHM_DIM_V15)
            z_f = z_2d.reshape(B)
            r_f = r_2d.reshape(B)
            g_f = g_3d.reshape(B, GOAL_DIM_V15)
            m_step = np.repeat((~prev_done).astype(np.float32), n_a)

            b_obs[t] = obs_f
            b_st[t] = st_exp
            b_av[t] = av_f
            b_la[t] = la.cpu().numpy()
            b_rh[t] = rh_f
            b_z[t] = z_f
            b_r[t] = r_f
            b_g[t] = g_f
            b_tm[t] = tm_2d.reshape(B)
            b_am[t] = am_2d.reshape(B)
            b_mask[t] = m_step

            ot = torch.as_tensor(obs_f, dtype=torch.float32, device=device)
            stt = torch.as_tensor(st_exp, dtype=torch.float32, device=device)
            avt = torch.as_tensor(av_f, dtype=torch.float32, device=device)
            rht = torch.as_tensor(rh_f, dtype=torch.float32, device=device)
            zt = torch.as_tensor(z_f, dtype=torch.long, device=device)
            rt = torch.as_tensor(r_f, dtype=torch.long, device=device)
            gt = torch.as_tensor(g_f, dtype=torch.float32, device=device)

            with torch.no_grad():
                acts_t, lp_t, vals_t, h_a, h_c = model.act_step(
                    ot, avt, la, rht, zt, rt, gt, h_a, state=stt, agent_id=ids_flat, h_critic=h_c, deterministic=False
                )
            acts_2d = acts_t.reshape(n_envs, n_a).cpu().numpy().astype(np.int64)
            for w in range(n_envs):
                for ag in range(n_a):
                    if av_np[w, ag, int(acts_2d[w, ag])] < 0.5:
                        acts_2d[w, ag] = int(np.argmax(av_np[w, ag]))
                sched.record_executed_actions(w, acts_2d[w])

            b_act[t] = acts_2d.reshape(B)
            b_logp[t] = lp_t.cpu().numpy()
            b_val[t] = vals_t.cpu().numpy()
            la = F.one_hot(torch.as_tensor(b_act[t], dtype=torch.long, device=device), num_classes=n_act).float()

            with vec.column(ledger_column):
                for w in range(n_envs):
                    vec.parents[w].send(("step", [int(x) for x in acts_2d[w]]))
                step_res = [c.recv() for c in vec.parents]
            total_native_steps += n_envs

            rew_2d = np.zeros((n_envs, n_a), dtype=np.float32)
            done_step = np.zeros(n_envs, dtype=bool)
            need_reset: List[int] = []

            for w, (o, s, a, r, done, info) in enumerate(step_res):
                if float(shaping_scale) > 0.0:
                    nxt_st = sched.plan_step_assignments(w, o, a, advance_counters=False)[0]
                    shp = rew_tracker.compute_step_shaping(w, nxt_st, sids_per_w[w], roles_per_w[w], archetype_by_skill)
                    rew_2d[w] = float(r) + float(shaping_scale) * shp
                else:
                    rew_2d[w] = float(r)
                if done:
                    done_step[w] = True
                    recent_wins.append(int(bool(info.get("battle_won", False))))
                    if len(recent_wins) > 200:
                        recent_wins.pop(0)
                    need_reset.append(w)
                else:
                    obs_np[w], st_np[w], av_np[w] = o, s, a

            if need_reset:
                for w in need_reset:
                    vec.parents[w].send(("reset", _next_spec(w)))
                for w in need_reset:
                    o, s, a, _ = vec.parents[w].recv()
                    _reset_w(w, o, s, a)

            b_rew[t] = rew_2d.reshape(B)
            prev_done = done_step

        # Bootstrap value at end of rollout
        with torch.no_grad():
            st_last = np.broadcast_to(st_np[:, None, :], (n_envs, n_a, state_dim)).reshape(B, state_dim)
            _, _, last_v, _, _ = model.act_step(
                torch.as_tensor(obs_np.reshape(B, obs_dim), dtype=torch.float32, device=device),
                torch.as_tensor(av_np.reshape(B, n_act), dtype=torch.float32, device=device),
                la,
                torch.as_tensor(b_rh[-1], dtype=torch.float32, device=device),
                torch.as_tensor(b_z[-1], dtype=torch.long, device=device),
                torch.as_tensor(b_r[-1], dtype=torch.long, device=device),
                torch.as_tensor(b_g[-1], dtype=torch.float32, device=device),
                h_a,
                state=torch.as_tensor(st_last, dtype=torch.float32, device=device),
                agent_id=ids_flat,
                h_critic=h_c,
                deterministic=False,
            )
            next_val = last_v.cpu().numpy()
            next_nonterm = np.repeat((~prev_done).astype(np.float32), n_a)

        adv = np.zeros_like(b_rew)
        gae = np.zeros(B, dtype=np.float32)
        for t in reversed(range(cur_T)):
            nt = next_nonterm if t == cur_T - 1 else b_mask[t + 1]
            nv = next_val if t == cur_T - 1 else b_val[t + 1]
            delta = b_rew[t] + gamma * nv * nt - b_val[t]
            gae = delta + gamma * gae_lambda * nt * gae
            adv[t] = gae
        ret = adv + b_val

        active_bool = (b_tm > 0.5) & (b_am > 0.5)
        n_train_samp = int(active_bool.sum())
        if n_train_samp > 1:
            adv = (adv - adv[active_bool].mean()) / (adv[active_bool].std() + 1e-8)

        alive_ret_np = ret[b_am > 0.5]
        if len(alive_ret_np) > 0:
            model.value_norm.update(torch.as_tensor(alive_ret_np, dtype=torch.float32, device=device))

        n_time_chunks = cur_T // cur_chunk
        B_tot = n_time_chunks * B

        def _chunkify(arr: np.ndarray) -> torch.Tensor:
            rest = arr.shape[2:]
            x = arr[:cur_T].reshape(n_time_chunks, cur_chunk, B, *rest)
            x = np.transpose(x, (1, 0, 2, *range(3, 3 + len(rest))))
            return torch.as_tensor(x.reshape(cur_chunk, B_tot, *rest), device=device)

        t_obs = _chunkify(b_obs).float()
        t_st = _chunkify(b_st).float()
        t_av = _chunkify(b_av).float()
        t_la = _chunkify(b_la).float()
        t_rh = _chunkify(b_rh).float()
        t_z = _chunkify(b_z).long()
        t_r = _chunkify(b_r).long()
        t_g = _chunkify(b_g).float()
        t_tm = _chunkify(b_tm * b_am).float()
        t_am = _chunkify(b_am).float()
        t_act = _chunkify(b_act).long()
        t_olp = _chunkify(b_logp).float()
        t_oval = _chunkify(b_val).float()
        t_adv = _chunkify(adv).float()
        t_ret = _chunkify(ret).float()
        t_mask = _chunkify(b_mask).float()
        t_ha_init = torch.as_tensor(b_ha[:cur_T:cur_chunk].reshape(1, B_tot, H), dtype=torch.float32, device=device)
        t_hc_init = torch.as_tensor(b_hc[:cur_T:cur_chunk].reshape(1, B_tot, H), dtype=torch.float32, device=device)
        t_ids = ids_flat.unsqueeze(0).expand(cur_chunk, B, n_a).repeat(1, n_time_chunks, 1)

        with torch.no_grad():
            t_ret_n = model.value_norm.normalize(t_ret)
            t_oval_n = model.value_norm.normalize(t_oval)
            t_ref_lp_all = None
            if use_kl and ref_model is not None:
                ref_logits, _ = ref_model.forward_sequence(t_obs, t_la, t_rh, t_z, t_r, t_g, t_ha_init, t_mask.unsqueeze(-1))
                ref_ml = ref_logits.masked_fill(t_av < 0.5, -1e9)
                t_ref_lp_all = F.log_softmax(ref_ml, dim=-1)

        model.train()
        do_actor = (upd > warmup_critic_updates) and (n_train_samp >= 16)
        mb_size = max(1, B_tot // max(1, num_mini_batch))
        last_pg = last_vf = last_ent = last_kl = 0.0
        early_stop_kl = False

        for _ep in range(ppo_epochs):
            if early_stop_kl:
                break
            perm = torch.randperm(B_tot, device=device)
            for s0 in range(0, B_tot, mb_size):
                mb = perm[s0 : s0 + mb_size]
                logits, v_pred_n = model.forward_sequence(
                    t_obs[:, mb],
                    t_la[:, mb],
                    t_rh[:, mb],
                    t_z[:, mb],
                    t_r[:, mb],
                    t_g[:, mb],
                    t_ha_init[:, mb],
                    t_mask[:, mb].unsqueeze(-1),
                    state=t_st[:, mb],
                    agent_id=t_ids[:, mb],
                    h_c_init=t_hc_init[:, mb],
                )
                assert v_pred_n is not None
                v_clipped = t_oval_n[:, mb] + (v_pred_n - t_oval_n[:, mb]).clamp(-clip_eps, clip_eps)
                vf1 = _huber_loss(v_pred_n - t_ret_n[:, mb])
                vf2 = _huber_loss(v_clipped - t_ret_n[:, mb])
                am_mb = t_am[:, mb]
                vf_loss = (torch.max(vf1, vf2) * am_mb).sum() / am_mb.sum().clamp_min(1.0)

                pg_loss = torch.tensor(0.0, device=device)
                ent_loss = torch.tensor(0.0, device=device)
                kl_pen = torch.tensor(0.0, device=device)
                tm_mb = t_tm[:, mb]

                if do_actor and float(tm_mb.sum().item()) > 0.5:
                    ml = logits.masked_fill(t_av[:, mb] < 0.5, -1e9)
                    dist = torch.distributions.Categorical(logits=ml)
                    new_lp = dist.log_prob(t_act[:, mb])
                    ent = dist.entropy()

                    log_rat = (new_lp - t_olp[:, mb]).clamp(-10.0, 10.0)
                    ratio = torch.exp(log_rat)
                    adv_mb = t_adv[:, mb]
                    s1 = ratio * adv_mb
                    s2 = torch.clamp(ratio, 1.0 - clip_eps, 1.0 + clip_eps) * adv_mb
                    denom = tm_mb.sum().clamp_min(1.0)
                    pg_loss = -(torch.min(s1, s2) * tm_mb).sum() / denom
                    ent_loss = (ent * tm_mb).sum() / denom

                    with torch.no_grad():
                        approx_kl = float((((ratio - 1.0) - log_rat) * tm_mb).sum().item() / denom.item())
                    last_kl = approx_kl
                    if approx_kl > 1.8 * target_kl:
                        early_stop_kl = True
                        break

                    if t_ref_lp_all is not None:
                        ref_lp_mb = t_ref_lp_all[:, mb]
                        ref_p_mb = ref_lp_mb.exp()
                        cur_lp_mb = F.log_softmax(ml, dim=-1)
                        leg_mb = (t_av[:, mb] > 0.5).float()
                        kl_tok = (ref_p_mb * (ref_lp_mb - cur_lp_mb) * leg_mb).sum(dim=-1).clamp(0.0, 10.0)
                        w_kl = slot_kl_vec[t_z[:, mb]] * tm_mb
                        kl_pen = (kl_tok * w_kl).sum() / denom

                loss = 0.5 * vf_loss + (pg_loss - cur_ent * ent_loss + kl_pen if do_actor else 0.0)
                opt.zero_grad()
                loss.backward()
                if do_actor:
                    torch.nn.utils.clip_grad_norm_(actor_params, 0.5)
                torch.nn.utils.clip_grad_norm_(critic_params, 0.5)
                opt.step()

                last_pg = float(pg_loss.item())
                last_vf = float(vf_loss.item())
                last_ent = float(ent_loss.item())

        if do_actor:
            actor_updates += 1

        if upd == 1 or upd % 12 == 0 or total_native_steps >= total_env_steps:
            rw = float(np.mean(recent_wins)) if recent_wins else 0.0
            row_h = dict(
                upd=upd,
                steps=total_native_steps,
                recent_wr=round(rw, 4),
                actor_updates=actor_updates,
                trainable_samp=n_train_samp,
                pg=round(last_pg, 4),
                vf=round(last_vf, 4),
                ent=round(last_ent, 4),
                kl=round(last_kl, 5),
            )
            history.append(row_h)
            print(
                f"[V15 PPO {tag}] upd={upd} steps={total_native_steps:,}/{total_env_steps:,} "
                f"wr200={rw*100:.1f}% act_upd={actor_updates} kl={last_kl:.4f}",
                flush=True,
            )

    # Verify exact mathematical 0.0 drift on frozen skill heads & frozen trunk!
    max_frozen_drift = 0.0
    for s, snap_list in frozen_head_snap.items():
        for p_old, p_cur in zip(snap_list, model.skill_heads[s].parameters()):
            max_frozen_drift = max(max_frozen_drift, float((p_cur.detach() - p_old).abs().max().item()))
    if freeze_trunk:
        cur_trunk_params = [model.type_emb] + [p for m in model.trunk_and_cond_modules() for p in m.parameters()]
        for p_old, p_cur in zip(frozen_trunk_snap, cur_trunk_params):
            max_frozen_drift = max(max_frozen_drift, float((p_cur.detach() - p_old).abs().max().item()))
    if max_frozen_drift > 0.0:
        raise AssertionError(f"Frozen parameter drift detected in `{tag}`: {max_frozen_drift}")

    out_ckpt = save_dir / "model_final.pt"
    model.save(
        out_ckpt,
        metadata=dict(
            tag=tag,
            steps=total_native_steps,
            trainable_skill_ids=list(trainable_skill_ids),
            freeze_trunk=freeze_trunk,
            actor_updates=actor_updates,
            max_frozen_drift=max_frozen_drift,
        ),
    )
    rec = dict(
        tag=tag,
        init_ckpt=str(init_ckpt),
        final_ckpt=str(out_ckpt),
        final_sha=sha(out_ckpt),
        native_env_steps=int(total_native_steps),
        actor_updates=int(actor_updates),
        trainable_agent_steps=int(trainable_agent_steps_total),
        parallel_group_steps=int(parallel_steps_total),
        skill_step_counts=dict(skill_steps_total),
        freeze_trunk=bool(freeze_trunk),
        max_frozen_drift=float(max_frozen_drift),
        recent_train_wr=round(float(np.mean(recent_wins)) if recent_wins else 0.0, 4),
        wall_clock_sec=round(time.monotonic() - t0, 1),
        history=history,
    )
    save_json(save_dir / "train_receipt.json", rec)
    return rec


def build_k0_reactive_base_v15(
    vec: LedgerEnv,
    save_dir: Path,
    *,
    demo_steps: int = 20_000,
    ppo_steps: int = 160_000,
    seed: int = 8100,
    device: torch.device = torch.device("cuda"),
) -> Dict[str, Any]:
    """Build shared `180,000`-step reactive `K0` (`20K` BC + `160K` PPO) + matched `20K` `gen_bc_init.pt`."""
    bc_rec = collect_k0_demos_and_bc_v15(
        vec,
        save_dir / "bc_20k",
        demo_steps=demo_steps,
        bc_epochs=12,
        seed=seed * 1000 + 11,
        device=device,
    )
    skill_to_slot = {sid: idx for idx, sid in enumerate(K0_NEURAL_SKILLS_V15)}
    arch_map = {
        "sk_focus_fire": "synchronized_focus_burst",
        "sk_kite_cooldown": "cooldown_kite_tempo",
        "sk_frontline_screen": "frontline_screen_division",
    }
    ppo_rec = train_multi_skill_ppo_v15(
        vec,
        Path(bc_rec["v15_bc_ckpt"]),
        default_k0_program_v15(),
        skill_to_slot,
        list(K0_NEURAL_SKILLS_V15),
        arch_map,
        save_dir / "k0_ppo_160k",
        tag=f"k0_reactive_s{seed}",
        freeze_trunk=False,
        total_env_steps=ppo_steps,
        rollout_len=80,
        actor_lr=2.0e-4,
        actor_lr_end=5.0e-5,
        critic_lr=5.5e-4,
        critic_lr_end=1.4e-4,
        shaping_scale=0.04,
        warmup_critic_updates=3,
        seed=seed * 1000 + 29,
        device=device,
    )
    out = dict(
        seed=seed,
        total_k0_steps=int(bc_rec["demo_steps"] + ppo_rec["native_env_steps"]),
        bc=bc_rec,
        ppo=ppo_rec,
        k0_ckpt=ppo_rec["final_ckpt"],
        k0_sha=ppo_rec["final_sha"],
        gen_bc_ckpt=bc_rec["gen_bc_ckpt"],
        gen_bc_sha=bc_rec["gen_bc_sha"],
        skill_to_slot=skill_to_slot,
        archetype_by_skill=arch_map,
    )
    save_json(save_dir / "k0_manifest.json", out)
    return out


def train_skill_dual_phase_v15(
    vec: LedgerEnv,
    init_ckpt: Path,
    practice_program: Dict[str, Any],
    skill_to_slot: Dict[str, int],
    new_skill_id: str,
    parent_skill_id: str,
    partner_skill_id: str,
    archetype_by_skill: Dict[str, str],
    target_cells: Sequence[str],
    save_dir: Path,
    tag: str,
    *,
    phase_a_steps: int = 56_000,
    phase_b_steps: int = 84_000,
    seed: int = 8100300,
    device: torch.device = torch.device("cuda"),
) -> Dict[str, Any]:
    """Run Phase A (`56K`, `freeze_trunk=True`, 0% old drift) + Phase B (`84K`, KL-anchored joint co-adaptation)."""
    rec_a = train_multi_skill_ppo_v15(
        vec,
        init_ckpt,
        practice_program,
        skill_to_slot,
        trainable_skill_ids=[new_skill_id],
        archetype_by_skill=archetype_by_skill,
        save_dir=save_dir / "phase_a_specialist",
        tag=f"{tag}_phaseA",
        freeze_trunk=True,
        warm_copy_from=(parent_skill_id, new_skill_id),
        target_cells=target_cells,
        focused_frac=0.65,
        total_env_steps=phase_a_steps,
        rollout_len=80,
        actor_lr=2.2e-4,
        actor_lr_end=6.0e-5,
        critic_lr=4.5e-4,
        critic_lr_end=1.4e-4,
        shaping_scale=0.06,
        warmup_critic_updates=1,
        seed=seed + 101,
        device=device,
    )

    all_allocated = sorted(skill_to_slot.keys(), key=lambda k: skill_to_slot[k])
    kl_map: Dict[str, float] = {}
    for sid in all_allocated:
        if sid == new_skill_id or (partner_skill_id != "none" and sid == partner_skill_id):
            kl_map[sid] = 0.003
        else:
            kl_map[sid] = 0.020

    rec_b = train_multi_skill_ppo_v15(
        vec,
        Path(rec_a["final_ckpt"]),
        practice_program,
        skill_to_slot,
        trainable_skill_ids=all_allocated,
        archetype_by_skill=archetype_by_skill,
        save_dir=save_dir / "phase_b_coadapt",
        tag=f"{tag}_phaseB",
        freeze_trunk=False,
        kl_by_skill_id=kl_map,
        target_cells=target_cells,
        focused_frac=0.30,
        total_env_steps=phase_b_steps,
        rollout_len=80,
        actor_lr=1.2e-4,
        actor_lr_end=3.0e-5,
        critic_lr=3.5e-4,
        critic_lr_end=9.0e-5,
        shaping_scale=0.03,
        warmup_critic_updates=1,
        seed=seed + 202,
        device=device,
    )
    out = dict(
        tag=tag,
        new_skill_id=new_skill_id,
        parent_skill_id=parent_skill_id,
        partner_skill_id=partner_skill_id,
        total_round_steps=int(rec_a["native_env_steps"] + rec_b["native_env_steps"]),
        phase_a=rec_a,
        phase_b=rec_b,
        phase_a_ckpt=rec_a["final_ckpt"],
        phase_b_ckpt=rec_b["final_ckpt"],
    )
    save_json(save_dir / "dual_phase_receipt.json", out)
    return out
