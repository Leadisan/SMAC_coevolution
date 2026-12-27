"""BiCoSkill V9 Pure Skill-Budget Trainer: Primitive BC Init + Base Skills + Zero-Forgetting New Skill RL + Joint Handover Adaptation.

100% of environment steps train skills and multi-skill handovers (ZERO monolithic combat backbone!):
  - `collect_primitive_demos_and_bc_v9`: 20K native steps from the 6 atomic local-obs primitives ->
      trains BOTH `SkillConditionedEntityPolicyV9` (multi-skill BC init) AND a matched `EntityTransformerV41ActorCritic`
      (`gen_bc_init.pt`) so external `GEN-EQ (1.0M)` receives the EXACT same 20K primitive prior!
  - `train_multi_skill_ppo_v9`: unified recurrent skill-conditioned MAPPO supporting:
      * Stage 1A (`180K`): Single-agent atomic micro skills (`slots 0..3`) + shared entity perception
      * Stage 1B (`250K`): Multi-agent cooperative skills (`slots 0..5`) LIVE under parallel multi-group execution
      * Stage 2A (`3 x 116.7K = 350K`): New skill exploration (`z_new`) with shared perception & old adapters
        FROZEN (`other_skills_max_drift == 0.0` asserted!) and focused target-cell sampling
      * Stage 2B (`3 x 66.7K = 200K`): Joint multi-skill composition & handover adaptation LIVE under the
        active `TacticalProgramV9` (NO monolithic backbone!)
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

from paper_coev.coev_v41.networks_v41 import EntityTransformerV41ActorCritic, _huber_loss
from paper_coev.coev_v5.ledger_env import LedgerEnv
from paper_coev.coev_v5.protocol_v5 import sha
from paper_coev.coev_v61.contracts_v61 import CELLS, opening_cell_from_label, spec_matches_scope
from paper_coev.coev_v9.policy_v9 import SkillConditionedEntityPolicyV9, load_v9_policy
from paper_coev.coev_v9.primitives_v9 import (
    BASE_NEURAL_SKILLS_V9,
    BASE_NEURAL_TO_PRIMITIVE,
    GOAL_DIM_V9,
    ROLE_TO_ID_V9,
    act_primitive_agent_v9,
)
from paper_coev.coev_v9.scheduler_v9 import (
    TeamSkillSchedulerV9,
    default_neural_kbase_program_v9,
)
from paper_coev.coev_v9.skill_tasks_v9 import DeduplicatedSubgoalRewardTrackerV9
from paper_coev.protocol import save_json
from paper_coev.vec_env import SMACv2EpisodeFactory


def _spec_matches_cells(spec: Dict[str, Any], target_cells: Sequence[str]) -> bool:
    if len(target_cells) >= len(CELLS):
        return True
    for c in target_cells:
        if spec_matches_scope(spec, str(c)):
            return True
    return False


def collect_primitive_demos_and_bc_v9(
    vec: LedgerEnv,
    save_dir: Path,
    *,
    demo_steps: int = 20_000,
    bc_epochs: int = 18,
    batch_seqs: int = 48,
    chunk_len: int = 16,
    seed: int = 21001000,
    device: torch.device = torch.device("cuda"),
    race: str = "protoss",
    n_units: int = 5,
) -> Dict[str, Any]:
    """Collect `demo_steps` from local-obs primitives labeled with `(z, r, g, a)` and train BOTH V9 & GEN BC inits."""
    torch.manual_seed(seed)
    np.random.seed(seed % (2**32 - 1))
    save_dir.mkdir(parents=True, exist_ok=True)
    t0 = time.monotonic()

    n_envs, n_a, n_act = vec.n_envs, vec.n_agents, vec.n_actions
    obs_dim, state_dim = vec.obs_shape, vec.state_shape
    base_prog = default_neural_kbase_program_v9()
    skill_to_slot = {sid: i for i, sid in enumerate(BASE_NEURAL_SKILLS_V9)}
    sched = TeamSkillSchedulerV9(base_prog, skill_to_slot, None, n_envs, device, race=race)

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

    target_steps = (int(demo_steps) // n_envs) * n_envs
    n_t = target_steps // n_envs
    B = n_envs * n_a

    buf_obs = np.zeros((n_t, B, obs_dim), dtype=np.float32)
    buf_av = np.zeros((n_t, B, n_act), dtype=np.float32)
    buf_la = np.zeros((n_t, B, n_act), dtype=np.float32)
    buf_z = np.zeros((n_t, B), dtype=np.int64)
    buf_r = np.zeros((n_t, B), dtype=np.int64)
    buf_g = np.zeros((n_t, B, GOAL_DIM_V9), dtype=np.float32)
    buf_act = np.zeros((n_t, B), dtype=np.int64)
    buf_alive = np.zeros((n_t, B), dtype=np.float32)
    buf_mask = np.ones((n_t, B), dtype=np.float32)

    prev_done = np.zeros(n_envs, dtype=bool)
    skill_demo_counts: Counter = Counter()
    demo_wins, demo_eps = 0, 0

    for t in range(n_t):
        buf_mask[t] = np.repeat((~prev_done).astype(np.float32), n_a)
        exec_list: List[List[int]] = []
        z_2d = np.zeros((n_envs, n_a), dtype=np.int64)
        r_2d = np.zeros((n_envs, n_a), dtype=np.int64)
        g_3d = np.zeros((n_envs, n_a, GOAL_DIM_V9), dtype=np.float32)
        act_2d = np.zeros((n_envs, n_a), dtype=np.int64)
        al_2d = np.zeros((n_envs, n_a), dtype=np.float32)

        for w in range(n_envs):
            st, sids, roles, _gms, g_vec, anchor_vecs, best_vis, best_atk = sched.plan_step_assignments(w, obs_np[w], av_np[w])
            al_2d[w] = st["alive"].astype(np.float32)
            g_3d[w] = g_vec
            row = np.zeros(n_a, dtype=np.int64)
            for ag in range(n_a):
                sid = sids[ag]
                z_2d[w, ag] = int(skill_to_slot[sid])
                r_2d[w, ag] = int(ROLE_TO_ID_V9.get(roles[ag], 0))
                if bool(st["alive"][ag]):
                    skill_demo_counts[sid] += 1
                prim_sid = BASE_NEURAL_TO_PRIMITIVE[sid]
                ai = act_primitive_agent_v9(prim_sid, ag, av_np[w, ag], anchor_vecs[ag], best_vis[ag], best_atk[ag], st)
                if av_np[w, ag, ai] < 0.5:
                    ai = int(np.argmax(av_np[w, ag]))
                row[ag] = ai
            act_2d[w] = row
            exec_list.append([int(x) for x in row])

        buf_obs[t] = obs_np.reshape(B, obs_dim)
        buf_av[t] = av_np.reshape(B, n_act)
        buf_la[t] = la_np.reshape(B, n_act)
        buf_z[t] = z_2d.reshape(B)
        buf_r[t] = r_2d.reshape(B)
        buf_g[t] = g_3d.reshape(B, GOAL_DIM_V9)
        buf_act[t] = act_2d.reshape(B)
        buf_alive[t] = al_2d.reshape(B)

        # Update last_act one-hot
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
            sched.step_idx[w] += 1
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

    # Slice [n_t, B, ...] into contiguous [chunk_len, N_chunks, ...] sequences for fast recurrent BC!
    n_c = n_t // chunk_len
    T_use = n_c * chunk_len

    def _chunk(arr: np.ndarray) -> torch.Tensor:
        tail = arr.shape[2:]
        x = arr[:T_use].reshape(n_c, chunk_len, B, *tail).transpose(1, 0, 2, *range(3, 3 + len(tail)))
        return torch.as_tensor(x.reshape(chunk_len, n_c * B, *tail))

    c_obs = _chunk(buf_obs).float()
    c_av = _chunk(buf_av).float()
    c_la = _chunk(buf_la).float()
    c_z = _chunk(buf_z).long()
    c_r = _chunk(buf_r).long()
    c_g = _chunk(buf_g).float()
    c_act = _chunk(buf_act).long()
    c_al = _chunk(buf_alive).float()
    c_m = _chunk(buf_mask).float()
    N_seq = c_obs.shape[1]

    # 1. Train `SkillConditionedEntityPolicyV9` BC Init
    v9_model = SkillConditionedEntityPolicyV9(obs_dim, state_dim, n_act, n_a, race=race).to(device)
    v9_model.train()
    opt_v9 = torch.optim.AdamW(v9_model.parameters(), lr=8e-4, weight_decay=1e-4)
    H = v9_model.hidden_dim
    v9_acc = 0.0
    for ep in range(1, bc_epochs + 1):
        lr_cur = 8e-4 + (ep - 1) / max(1, bc_epochs - 1) * (1.2e-4 - 8e-4)
        for pg in opt_v9.param_groups:
            pg["lr"] = lr_cur
        perm = torch.randperm(N_seq)
        tot_ok = tot_n = 0.0
        for s0 in range(0, N_seq, batch_seqs):
            idx = perm[s0 : s0 + batch_seqs]
            k = len(idx)
            bo = c_obs[:, idx].to(device)
            bav = c_av[:, idx].to(device)
            bla = c_la[:, idx].to(device)
            bz = c_z[:, idx].to(device)
            br = c_r[:, idx].to(device)
            bg = c_g[:, idx].to(device)
            ba = c_act[:, idx].to(device)
            bal = c_al[:, idx].to(device)
            bm = c_m[:, idx].to(device).unsqueeze(-1)
            h0 = torch.zeros(1, k, H, device=device)
            logits, _ = v9_model.forward_sequence(bo, bla, bz, br, bg, h0, bm)
            ml = logits.masked_fill(bav < 0.5, -1e9)
            # Smooth only over legal actions. Unavailable actions have no finite targets.
            lp = F.log_softmax(ml, dim=-1)
            hard = -lp.gather(-1, ba.unsqueeze(-1)).squeeze(-1)
            legal = (bav > 0.5).float()
            smooth = -(lp * legal).sum(-1) / legal.sum(-1).clamp_min(1.)
            loss_all = (0.92 * hard + 0.08 * smooth).reshape(-1)
            ce_loss = (loss_all * bal.reshape(-1)).sum() / bal.sum().clamp_min(1.0)
            leg_m = (bav > 0.5).float() * bal.unsqueeze(-1)
            logit_reg = ((logits.pow(2) * leg_m).sum() / leg_m.sum().clamp_min(1.0)) * 5e-4
            loss = ce_loss + logit_reg
            opt_v9.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(v9_model.parameters(), 1.0)
            opt_v9.step()
            with torch.no_grad():
                pred = ml.argmax(dim=-1)
                tot_ok += float(((pred == ba).float() * bal).sum().item())
                tot_n += float(bal.sum().item())
        v9_acc = tot_ok / max(1.0, tot_n)

    v9_ckpt = save_dir / "v9_bc_init.pt"
    v9_model.save(v9_ckpt, metadata=dict(stage="v9_bc_init", demo_steps=target_steps, bc_acc=round(v9_acc, 4)))

    # 2. Train MATCHED Monolithic `EntityTransformerV41ActorCritic` on the EXACT SAME 20K demos for fair GEN-EQ!
    gen_model = EntityTransformerV41ActorCritic(obs_dim, state_dim, n_act, n_a, race=race).to(device)
    gen_model.train()
    opt_g = torch.optim.AdamW(gen_model.parameters(), lr=8e-4, weight_decay=1e-4)
    ids_dummy = torch.zeros((chunk_len, batch_seqs, n_a), device=device)
    g_acc = 0.0
    for ep in range(1, bc_epochs + 1):
        lr_cur = 8e-4 + (ep - 1) / max(1, bc_epochs - 1) * (1.2e-4 - 8e-4)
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
            # Smooth only over legal actions. Unavailable actions have no finite targets.
            lp = F.log_softmax(ml, dim=-1)
            hard = -lp.gather(-1, ba.unsqueeze(-1)).squeeze(-1)
            legal = (bav > 0.5).float()
            smooth = -(lp * legal).sum(-1) / legal.sum(-1).clamp_min(1.)
            loss_all = (0.92 * hard + 0.08 * smooth).reshape(-1)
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
    gen_model.save(gen_ckpt, metadata=dict(stage="gen_bc_init_matched_20k", demo_steps=target_steps, bc_acc=round(g_acc, 4)))

    rec = dict(
        demo_steps=int(target_steps),
        demo_episodes=int(demo_eps),
        demo_primitive_wr=round(demo_wins / max(1, demo_eps), 4),
        skill_demo_counts=dict(skill_demo_counts),
        v9_bc_ckpt=str(v9_ckpt),
        v9_bc_sha=sha(v9_ckpt),
        v9_bc_acc=round(v9_acc, 4),
        gen_bc_ckpt=str(gen_ckpt),
        gen_bc_sha=sha(gen_ckpt),
        gen_bc_acc=round(g_acc, 4),
        wall_clock_sec=round(time.monotonic() - t0, 1),
    )
    save_json(save_dir / "bc_metrics.json", rec)
    print(
        f"[V9 BC INIT] steps={target_steps:,} prim_wr={rec['demo_primitive_wr']*100:.1f}% | "
        f"v9_bc_acc={v9_acc*100:.1f}% | gen_bc_acc={g_acc*100:.1f}% ({rec['wall_clock_sec']}s)",
        flush=True,
    )
    return rec


def train_multi_skill_ppo_v9(
    vec: LedgerEnv,
    init_ckpt: Path,
    program: Dict[str, Any],
    skill_to_slot: Dict[str, int],
    trainable_skill_ids: Sequence[str],
    archetype_by_skill: Dict[str, str],
    save_dir: Path,
    tag: str,
    *,
    freeze_shared: bool = False,
    warm_copy_from: Optional[Tuple[str, str]] = None,  # (parent_skill_id, new_skill_id)
    warm_copy_pairs: Optional[Sequence[Tuple[str, str]]] = None,
    weights_by_skill: Optional[Dict[str, Dict[str, float]]] = None,
    target_cells: Sequence[str] = CELLS,
    focused_frac: float = 0.0,
    total_env_steps: int = 116_667,
    rollout_len: int = 128,
    chunk_len: int = 16,
    ppo_epochs: int = 5,
    num_mini_batch: int = 2,
    actor_lr: float = 1.1e-4,
    actor_lr_end: float = 2.5e-5,
    critic_lr: float = 3.2e-4,
    critic_lr_end: float = 8.0e-5,
    clip_eps: float = 0.14,
    entropy_coef_start: float = 0.0035,
    entropy_coef_end: float = 0.0005,
    kl_coef_start: float = 0.0,
    kl_coef_end: float = 0.0,
    target_kl: float = 0.025,
    gamma: float = 0.99,
    gae_lambda: float = 0.95,
    shaping_scale: float = 0.05,
    warmup_critic_updates: int = 2,
    ledger_column: str = "skill_train",
    seed: int = 21010000,
    device: torch.device = torch.device("cuda"),
    race: str = "protoss",
    n_units: int = 5,
) -> Dict[str, Any]:
    """Exact-budget recurrent skill-conditioned MAPPO (0% drift on frozen skills when `freeze_shared=True`!)."""
    torch.manual_seed(seed)
    np.random.seed(seed % (2**32 - 1))
    save_dir.mkdir(parents=True, exist_ok=True)
    t0 = time.monotonic()

    copy_pairs: List[Tuple[str, str]] = []
    if warm_copy_from is not None:
        copy_pairs.append(warm_copy_from)
    if warm_copy_pairs is not None:
        copy_pairs.extend(warm_copy_pairs)

    model, _ = load_v9_policy(init_ckpt, device)
    for src_sid, dst_sid in copy_pairs:
        model.warm_copy_skill_slot(int(skill_to_slot[src_sid]), int(skill_to_slot[dst_sid]))
    model.train()

    ref_model, _ = load_v9_policy(init_ckpt, device)
    for src_sid, dst_sid in copy_pairs:
        ref_model.warm_copy_skill_slot(int(skill_to_slot[src_sid]), int(skill_to_slot[dst_sid]))
    ref_model.eval()
    for p in ref_model.parameters():
        p.requires_grad_(False)

    trainable_slots = sorted(set(int(skill_to_slot[s]) for s in trainable_skill_ids))
    frozen_slots = [s for s in range(model.max_skills) if s not in trainable_slots]
    actor_params, critic_params = model.configure_trainable_skills(trainable_slots, freeze_shared=freeze_shared, train_critic=True)
    opt = torch.optim.Adam(
        [{"params": actor_params, "lr": actor_lr}, {"params": critic_params, "lr": critic_lr}],
        eps=1e-5,
    )

    # Snapshot frozen skill parameters for explicit mathematical zero-drift verification!
    frozen_adapter_snap = {
        s: [p.detach().clone() for p in model.skill_adapters[s].parameters()]
        for s in frozen_slots
    }
    frozen_z_snap = model.z_embed.weight[frozen_slots].detach().clone() if frozen_slots else None

    n_envs, n_a, n_act = vec.n_envs, vec.n_agents, vec.n_actions
    obs_dim, state_dim = vec.obs_shape, vec.state_shape
    B = n_envs * n_a
    H = model.hidden_dim
    ids_flat = torch.eye(n_a, device=device).unsqueeze(0).expand(n_envs, n_a, n_a).reshape(B, n_a)
    target_steps = max(n_envs * 2, (int(total_env_steps) // n_envs) * n_envs)
    n_updates = max(1, (target_steps + rollout_len * n_envs - 1) // (rollout_len * n_envs))

    n_focused = int(round(n_envs * float(focused_frac))) if len(target_cells) < len(CELLS) else 0
    factories = [SMACv2EpisodeFactory(race=race, regime="in_dist", n_units=n_units, seed=seed + 1307 * (w + 1)) for w in range(n_envs)]

    def _next_spec(w: int) -> Dict[str, Any]:
        if w < n_focused:
            for _ in range(100):
                sp = factories[w].next_spec()
                if _spec_matches_cells(sp, target_cells):
                    return sp
        return factories[w].next_spec()

    sched = TeamSkillSchedulerV9(program, skill_to_slot, None, n_envs, device, race=race)
    rew_tracker = DeduplicatedSubgoalRewardTrackerV9(n_envs, race=race)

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
        st0 = sched.plan_step_assignments(w, o, a)[0]
        # Re-reset counters cleanly after initial state peek
        sched.reset_env(w, obs=o, avail=a)
        rew_tracker.reset_env(w, o, st0)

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
    dead_slots_in_mask = 0
    recent_wins: List[int] = []
    history: List[Dict[str, Any]] = []

    for upd in range(1, n_updates + 1):
        rem = target_steps - total_native_steps
        cur_T = min(rollout_len, rem // n_envs)
        if cur_T < 2:
            break

        cur_chunk = math.gcd(int(chunk_len), cur_T)
        progress = min(1.0, total_native_steps / max(1, target_steps))
        cos_f = 0.5 * (1.0 + math.cos(math.pi * progress))
        opt.param_groups[0]["lr"] = actor_lr_end + (actor_lr - actor_lr_end) * cos_f
        opt.param_groups[1]["lr"] = critic_lr_end + (critic_lr - critic_lr_end) * cos_f
        cur_ent = entropy_coef_end + (entropy_coef_start - entropy_coef_end) * cos_f
        cur_kl = kl_coef_end + (kl_coef_start - kl_coef_end) * cos_f

        b_obs = np.zeros((cur_T, B, obs_dim), dtype=np.float32)
        b_st = np.zeros((cur_T, B, state_dim), dtype=np.float32)
        b_av = np.zeros((cur_T, B, n_act), dtype=np.float32)
        b_la = np.zeros((cur_T, B, n_act), dtype=np.float32)
        b_z = np.zeros((cur_T, B), dtype=np.int64)
        b_r = np.zeros((cur_T, B), dtype=np.int64)
        b_g = np.zeros((cur_T, B, GOAL_DIM_V9), dtype=np.float32)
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
            z_2d = np.zeros((n_envs, n_a), dtype=np.int64)
            r_2d = np.zeros((n_envs, n_a), dtype=np.int64)
            g_3d = np.zeros((n_envs, n_a, GOAL_DIM_V9), dtype=np.float32)
            tm_2d = np.zeros((n_envs, n_a), dtype=np.float32)
            am_2d = np.zeros((n_envs, n_a), dtype=np.float32)
            sids_per_w: List[List[str]] = []
            prim_override: Dict[Tuple[int, int], int] = {}

            for w in range(n_envs):
                st, sids, roles, _gms, g_vec, anchor_vecs, best_vis, best_atk = sched.plan_step_assignments(w, obs_np[w], av_np[w])
                sids_per_w.append(sids)
                alive_b = st["alive"]
                am_2d[w] = alive_b.astype(np.float32)
                g_3d[w] = g_vec
                active_set = set()
                for ag in range(n_a):
                    sid = sids[ag]
                    r_2d[w, ag] = int(ROLE_TO_ID_V9.get(roles[ag], 0))
                    if sid in skill_to_slot:
                        sl = int(skill_to_slot[sid])
                        z_2d[w, ag] = sl
                        if bool(alive_b[ag]):
                            active_set.add(sid)
                            skill_steps_total[sid] += 1
                            if sl in trainable_slot_set:
                                tm_2d[w, ag] = 1.0
                                trainable_agent_steps_total += 1
                    else:
                        z_2d[w, ag] = 0
                        if bool(alive_b[ag]):
                            active_set.add(sid)
                            skill_steps_total[sid] += 1
                        prim_override[(w, ag)] = act_primitive_agent_v9(sid, ag, av_np[w, ag], anchor_vecs[ag], best_vis[ag], best_atk[ag], st)
                if len(active_set) >= 2:
                    parallel_steps_total += 1
                dead_slots_in_mask += int(((tm_2d[w] > 0.5) & (~alive_b)).sum())

            st_exp = np.broadcast_to(st_np[:, None, :], (n_envs, n_a, state_dim)).reshape(B, state_dim)
            obs_f = obs_np.reshape(B, obs_dim)
            av_f = av_np.reshape(B, n_act)
            z_f = z_2d.reshape(B)
            r_f = r_2d.reshape(B)
            g_f = g_3d.reshape(B, GOAL_DIM_V9)
            m_step = np.repeat((~prev_done).astype(np.float32), n_a)

            b_obs[t] = obs_f
            b_st[t] = st_exp
            b_av[t] = av_f
            b_la[t] = la.cpu().numpy()
            b_z[t] = z_f
            b_r[t] = r_f
            b_g[t] = g_f
            b_tm[t] = tm_2d.reshape(B)
            b_am[t] = am_2d.reshape(B)
            b_mask[t] = m_step

            ot = torch.as_tensor(obs_f, dtype=torch.float32, device=device)
            stt = torch.as_tensor(st_exp, dtype=torch.float32, device=device)
            avt = torch.as_tensor(av_f, dtype=torch.float32, device=device)
            zt = torch.as_tensor(z_f, dtype=torch.long, device=device)
            rt = torch.as_tensor(r_f, dtype=torch.long, device=device)
            gt = torch.as_tensor(g_f, dtype=torch.float32, device=device)

            with torch.no_grad():
                acts_t, lp_t, vals_t, h_a, h_c = model.act_step(
                    ot, avt, la, zt, rt, gt, h_a, state=stt, agent_id=ids_flat, h_critic=h_c, deterministic=False
                )
            acts_2d = acts_t.reshape(n_envs, n_a).cpu().numpy().astype(np.int64)
            for (w, ag), pa in prim_override.items():
                acts_2d[w, ag] = pa
            for w in range(n_envs):
                for ag in range(n_a):
                    if av_np[w, ag, int(acts_2d[w, ag])] < 0.5:
                        acts_2d[w, ag] = int(np.argmax(av_np[w, ag]))

            b_act[t] = acts_2d.reshape(B)
            b_logp[t] = lp_t.cpu().numpy()
            b_val[t] = vals_t.cpu().numpy()
            la = F.one_hot(torch.as_tensor(b_act[t], dtype=torch.long, device=device), num_classes=n_act).float()

            av_prev_copy = av_np.copy()
            with vec.column(ledger_column):
                for w in range(n_envs):
                    vec.parents[w].send(("step", [int(x) for x in acts_2d[w]]))
                step_res = [c.recv() for c in vec.parents]
            total_native_steps += n_envs

            rew_2d = np.zeros((n_envs, n_a), dtype=np.float32)
            done_step = np.zeros(n_envs, dtype=bool)
            need_reset: List[int] = []

            for w, (o, s, a, r, done, info) in enumerate(step_res):
                sched.step_idx[w] += 1
                # Compute bounded per-agent archetype subgoal shaping + native SMACv2 team reward!
                from paper_coev.coev_v9.primitives_v9 import extract_live_team_state_v9

                nxt_st = extract_live_team_state_v9(
                    o, a, step_idx=sched.step_idx[w], first_contact_step=sched.first_contact_step[w], opening_cell=sched.opening_cell[w], race=race
                )
                shp = rew_tracker.compute_step_shaping(
                    w, o, nxt_st, sids_per_w[w], acts_2d[w], av_prev_copy[w], archetype_by_skill, weights_by_skill
                )
                rew_2d[w] = float(r) + float(shaping_scale) * shp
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

        # Bootstrap final value using last step's (z, r, g)
        with torch.no_grad():
            st_last = np.broadcast_to(st_np[:, None, :], (n_envs, n_a, state_dim)).reshape(B, state_dim)
            _, _, last_v, _, _ = model.act_step(
                torch.as_tensor(obs_np.reshape(B, obs_dim), dtype=torch.float32, device=device),
                torch.as_tensor(av_np.reshape(B, n_act), dtype=torch.float32, device=device),
                la,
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

        # Truncated BPTT chunking (`chunk_len=16`, exact V4.1 formulation!)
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
            if cur_kl > 0.0:
                ref_logits, _ = ref_model.forward_sequence(t_obs, t_la, t_z, t_r, t_g, t_ha_init, t_mask.unsqueeze(-1))
                ref_logits = ref_logits.masked_fill(t_av < 0.5, -1e9)
                ref_probs = F.softmax(ref_logits, dim=-1)
                ref_logp = F.log_softmax(ref_logits, dim=-1)
            else:
                ref_probs = None
                ref_logp = None

        model.train()
        mb_size = max(1, B_tot // num_mini_batch)
        warmup = upd <= warmup_critic_updates
        ep_v, ep_kl = [], []
        batch_had_actor_grad = False

        for _ in range(ppo_epochs):
            perm = torch.randperm(B_tot, device=device)
            early_stop = False
            for start in range(0, B_tot, mb_size):
                idx = perm[start : start + mb_size]
                mb_obs = t_obs[:, idx]
                mb_st = t_st[:, idx]
                mb_av = t_av[:, idx]
                mb_la = t_la[:, idx]
                mb_z = t_z[:, idx]
                mb_r = t_r[:, idx]
                mb_g = t_g[:, idx]
                mb_ids = t_ids[:, idx]
                mb_act = t_act[:, idx]
                mb_olp = t_olp[:, idx]
                mb_adv = t_adv[:, idx]
                mb_ret_n = t_ret_n[:, idx]
                mb_oval_n = t_oval_n[:, idx]
                mb_m = t_mask[:, idx].unsqueeze(-1)
                mb_tm = t_tm[:, idx]
                mb_am = t_am[:, idx]

                logits, vals_n = model.forward_sequence(
                    mb_obs, mb_la, mb_z, mb_r, mb_g, t_ha_init[:, idx], mb_m,
                    state=mb_st, agent_id=mb_ids, h_c_init=t_hc_init[:, idx],
                )
                assert vals_n is not None
                ml = logits.masked_fill(mb_av < 0.5, -1e9)
                dist = torch.distributions.Categorical(logits=ml)
                new_lp = dist.log_prob(mb_act)
                ent = dist.entropy()

                am_sum = mb_am.sum().clamp_min(1.0)
                v_clipped = mb_oval_n + (vals_n - mb_oval_n).clamp(-clip_eps, clip_eps)
                v_loss = (torch.max(_huber_loss(mb_ret_n - vals_n), _huber_loss(mb_ret_n - v_clipped)) * mb_am).sum() / am_sum

                tm_val = float(mb_tm.sum().item())
                if (not warmup) and tm_val > 0.5:
                    tm_sum = mb_tm.sum().clamp_min(1.0)
                    log_ratio = (new_lp - mb_olp).clamp(-10.0, 10.0)
                    ratio = torch.exp(log_ratio)
                    surr1 = ratio * mb_adv
                    surr2 = torch.clamp(ratio, 1.0 - clip_eps, 1.0 + clip_eps) * mb_adv
                    pg_loss = -(torch.min(surr1, surr2) * mb_tm).sum() / tm_sum
                    ent_mean = (ent * mb_tm).sum() / tm_sum
                    approx_kl = (0.5 * ((new_lp - mb_olp) ** 2) * mb_tm).sum().item() / float(tm_sum.item())
                    if cur_kl > 0.0 and ref_probs is not None and ref_logp is not None:
                        cur_lp = F.log_softmax(ml, dim=-1)
                        leg = (mb_av > 0.5).float()
                        kl_ref = (((ref_probs[:, idx] * (ref_logp[:, idx] - cur_lp)) * leg).sum(dim=-1) * mb_tm).sum() / tm_sum
                    else:
                        kl_ref = torch.tensor(0.0, device=device)
                    loss = pg_loss + 0.5 * v_loss - cur_ent * ent_mean + cur_kl * kl_ref
                else:
                    approx_kl = 0.0
                    kl_ref = torch.tensor(0.0, device=device)
                    loss = v_loss

                opt.zero_grad()
                loss.backward()

                # STRICT zero-forgetting gradient mask on frozen z_embed rows!
                if model.z_embed.weight.grad is not None and frozen_slots:
                    model.z_embed.weight.grad[frozen_slots] = 0.0

                if (not warmup) and tm_val > 0.5:
                    gn = sum(float(p.grad.abs().sum().item()) for p in actor_params if p.grad is not None)
                    if gn > 1e-10:
                        batch_had_actor_grad = True

                if actor_params:
                    torch.nn.utils.clip_grad_norm_(actor_params, 2.0)
                if critic_params:
                    torch.nn.utils.clip_grad_norm_(critic_params, 5.0)
                opt.step()
                ep_v.append(float(v_loss.item()))
                ep_kl.append(float(approx_kl))
                if (not warmup) and approx_kl > target_kl * 1.5:
                    early_stop = True
                    break
            if early_stop:
                break

        if batch_had_actor_grad:
            actor_updates += 1

        if upd == 1 or upd == n_updates or total_native_steps >= target_steps or upd % max(1, n_updates // 8) == 0:
            wr = float(np.mean(recent_wins)) if recent_wins else 0.0
            fps = total_native_steps / max(1e-3, time.monotonic() - t0)
            par_r = parallel_steps_total / max(1, total_native_steps)
            row = dict(
                update=upd,
                steps=total_native_steps,
                fps=round(fps, 1),
                recent_wr=round(wr, 4),
                actor_updates=actor_updates,
                trainable_agent_steps=trainable_agent_steps_total,
                parallel_rate=round(par_r, 3),
                v_loss=round(float(np.mean(ep_v)), 4),
                ref_kl=round(float(np.mean(ep_kl)), 5),
            )
            history.append(row)
            print(
                f"[{tag}] upd={upd}/{n_updates} steps={total_native_steps}/{target_steps} fps={fps:.0f} "
                f"wr={wr*100:.1f}% act_upd={actor_updates} tr_ag={trainable_agent_steps_total:,} "
                f"par={par_r*100:.1f}% v={row['v_loss']:.3f} kl={row['ref_kl']:.4f}"
                + (" [WARMUP]" if warmup else ""),
                flush=True,
            )

    if dead_slots_in_mask != 0:
        raise RuntimeError(f"Non-zero dead slots in mask: {dead_slots_in_mask}")

    # Mathematical zero-forgetting check on ALL frozen skill adapters & embeddings!
    max_frozen_drift = 0.0
    for s in frozen_slots:
        for p, snap in zip(model.skill_adapters[s].parameters(), frozen_adapter_snap[s]):
            max_frozen_drift = max(max_frozen_drift, float((p.detach() - snap).abs().max().item()))
    if frozen_z_snap is not None:
        max_frozen_drift = max(max_frozen_drift, float((model.z_embed.weight[frozen_slots].detach() - frozen_z_snap).abs().max().item()))
    if freeze_shared and max_frozen_drift > 1e-12:
        raise RuntimeError(f"Frozen skill drift detected: {max_frozen_drift}")

    # Verify trainable skill weights genuinely moved
    trainable_max_delta = 0.0
    for s in trainable_slots:
        for p, r in zip(model.skill_adapters[s].parameters(), ref_model.skill_adapters[s].parameters()):
            trainable_max_delta = max(trainable_max_delta, float((p.detach() - r.detach()).abs().max().item()))

    if total_native_steps != total_env_steps or dead_slots_in_mask:
        raise ValueError("Inexact interaction budget or invalid actor mask")
    if actor_updates < 1 or trainable_agent_steps_total < 1 or not math.isfinite(trainable_max_delta) or trainable_max_delta <= 0:
        raise ValueError("Cannot admit an inactive or unchanged skill")
    if not all(torch.isfinite(p).all() for p in model.parameters()):
        raise ValueError("Nonfinite skill policy")
    final_ckpt = save_dir / "model_final.pt"
    model.save(
        final_ckpt,
        metadata=dict(
            tag=tag,
            init_ckpt=str(init_ckpt),
            init_sha=sha(init_ckpt),
            trainable_skill_ids=list(trainable_skill_ids),
            freeze_shared=bool(freeze_shared),
            total_native_steps=int(total_native_steps),
        ),
    )
    summary = dict(
        tag=tag,
        ckpt=str(final_ckpt),
        final_sha=sha(final_ckpt),
        init_sha=sha(init_ckpt),
        trainable_skill_ids=list(trainable_skill_ids),
        freeze_shared=bool(freeze_shared),
        total_native_steps=int(total_native_steps),
        actor_updates=int(actor_updates),
        trainable_agent_steps_total=int(trainable_agent_steps_total),
        trainable_max_delta=round(trainable_max_delta, 6),
        max_frozen_skill_drift=float(max_frozen_drift),
        skill_steps_total=dict(skill_steps_total),
        alive_agent_steps=int(sum(skill_steps_total.values())),
        eligible_actor_fraction=trainable_agent_steps_total/max(1,sum(skill_steps_total.values())),
        parallel_group_rate=round(parallel_steps_total / max(1, total_native_steps), 4),
        confirmed_kills_total=int(sum(rew_tracker.confirmed_kills)),
        unknown_disappears_total=int(sum(rew_tracker.unknown_disappears)),
        dead_slots_in_mask=int(dead_slots_in_mask),
        wall_clock_sec=round(time.monotonic() - t0, 1),
        history=history,
    )
    save_json(save_dir / "train_log.json", summary)
    return summary
