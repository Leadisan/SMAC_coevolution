"""BiCoSkill V4.1 Master Pipeline: 85%+ Push with Local Entity-Interaction Transformer,
Anti-Collapse PPO, and Upper-Driven Specialist Co-Evolution.

Zero modifications to frozen paper_coev/ or baselines/ files.
Reuses frozen V4 confirmation panels (strictly unseen `confirm_test_300` + OOD + `6v6_150`)
so every V4.1 result is 100% strictly paired (`assert_paired`) with V4, LLM-Only, and official baselines!
"""
from __future__ import annotations

import argparse
from collections import defaultdict
import json
from pathlib import Path
import time
from typing import Any, Dict, List, Optional

import numpy as np
import torch

from paper_coev.config import ROOT, configure_runtime

configure_runtime()

from paper_coev.coev_options.options import (
    OptionSubprocVecEnv,
    RegroupOptionEnv,
    evaluate_regroup_skill,
)
from paper_coev.coev_v41.networks_v41 import (
    EntityTransformerV41ActorCritic,
    load_v41_model,
    train_v41_ppo,
)
from paper_coev.coev_v41.skills_v41 import (
    MultiSkillCoordinatorRunner,
    V41CombatEnv,
    combat_bucket_key,
)
from paper_coev.coev_v41.upper_v41 import (
    ALL_COMBAT_BUCKETS,
    make_shuffled_capability_card_v41,
    plan_from_capability_card_v41,
)
from paper_coev.distillation import distill
from paper_coev.networks import LLMOnlyPolicyRunner
from paper_coev.protocol import assert_paired, paired_stats, save_json
from paper_coev.vec_env import load_frozen_panel


L15_PANEL_DIR = ROOT / "paper_coev/runs/v2_protoss_400k_s101/panels"
V4_DIR = ROOT / "paper_coev/runs/bicoskill_v4_s101"
V41_DIR = ROOT / "paper_coev/runs/bicoskill_v41_s101"


def _load_json(p: Path) -> Any:
    return json.loads(Path(p).read_text(encoding="utf-8"))


def _eval_cached(
    vec: OptionSubprocVecEnv,
    panel: Dict[str, Any],
    runner: Any,
    out_path: Path,
    label: str,
    fallback_cache: Optional[Path] = None,
) -> Dict[str, Any]:
    for cand in [out_path, fallback_cache]:
        if cand is not None and cand.exists():
            cached = _load_json(cand)
            if cached.get("panel_sha256") == panel.get("sha256") and cached.get("n") == panel.get("n_episodes"):
                if cand != out_path:
                    save_json(out_path, cached)
                print(f"[CACHE] {label}: {cached['wins']}/{cached['n']} ({cached['win_rate']*100:.1f}%)", flush=True)
                return cached
    t0 = time.time()
    res = vec.evaluate_panel(panel, runner, deterministic=True, strict_restart=True)
    save_json(out_path, res)
    print(
        f"[EVAL] {label}: {res['wins']}/{res['n']} ({res['win_rate']*100:.1f}%, "
        f"CI {res['ci95'][0]*100:.1f}-{res['ci95'][1]*100:.1f}%) ret={res['mean_return']:.2f} ({time.time()-t0:.1f}s)",
        flush=True,
    )
    return res


def _distill_v41_bc(vec: OptionSubprocVecEnv, save_dir: Path, n_demos: int, seed: int, device: torch.device) -> Dict[str, Any]:
    """Collect transparent LLM-Only demos and distill cleanly into EntityTransformerV41ActorCritic (logit_scale=1.0)."""
    save_dir.mkdir(parents=True, exist_ok=True)
    ckpt_path = save_dir / "model_final.pt"
    log_path = save_dir / "bc_log.json"
    if ckpt_path.exists() and log_path.exists():
        log = _load_json(log_path)
        print(f"[CACHE] V4.1 BC exists ({log['env_steps_used']} steps, acc={log['validation_action_acc']*100:.1f}%)", flush=True)
        return dict(ckpt_path=str(ckpt_path), **log)

    t0 = time.time()
    torch.manual_seed(seed)
    np.random.seed(seed)
    vec.set_regime("in_dist", seed=seed * 53 + 7)
    obs_np, st_np, av_np, _ = vec.reset_all()
    teacher = LLMOnlyPolicyRunner(race=vec.race, n_agents=vec.n_agents)
    n_envs, n_agents, n_actions = vec.n_envs, vec.n_agents, vec.n_actions
    obs_dim, state_dim = vec.obs_shape, vec.state_shape

    cur = [dict(obs=[], state=[], avail=[], la=[], act=[], active=[], rew=[]) for _ in range(n_envs)]
    la_np = np.zeros((n_envs, n_agents, n_actions), dtype=np.float32)
    episodes = []
    wins, total_steps = 0, 0
    ids_all = list(range(n_envs))

    while len(episodes) < n_demos:
        acts = teacher.act(obs_np, av_np, ids_all, deterministic=True)
        no, ns, na, rw, dn, infos = vec.step_auto(acts)
        total_steps += n_envs
        for w in range(n_envs):
            st_rep = np.broadcast_to(st_np[w : w + 1], (n_agents, state_dim)).copy()
            active = (np.sum(av_np[w, :, 1:], axis=-1) > 0.5).astype(np.float32)
            cur[w]["obs"].append(obs_np[w].copy())
            cur[w]["state"].append(st_rep)
            cur[w]["avail"].append(av_np[w].copy())
            cur[w]["la"].append(la_np[w].copy())
            cur[w]["act"].append(acts[w].copy())
            cur[w]["active"].append(active)
            cur[w]["rew"].append(float(rw[w]))
            oh = np.zeros((n_agents, n_actions), dtype=np.float32)
            oh[np.arange(n_agents), acts[w]] = 1.0
            la_np[w] = oh
            if dn[w]:
                if len(episodes) < n_demos:
                    L = len(cur[w]["rew"])
                    rews = np.asarray(cur[w]["rew"], dtype=np.float32)
                    mc = np.zeros(L, dtype=np.float32)
                    g = 0.0
                    for t in reversed(range(L)):
                        g = rews[t] + 0.99 * g
                        mc[t] = g
                    episodes.append(dict(
                        obs=np.stack(cur[w]["obs"]), state=np.stack(cur[w]["state"]),
                        avail=np.stack(cur[w]["avail"]), la=np.stack(cur[w]["la"]),
                        act=np.stack(cur[w]["act"]), active=np.stack(cur[w]["active"]),
                        ret=np.broadcast_to(mc[:, None], (L, n_agents)).copy(),
                    ))
                    if infos[w].get("battle_won", False):
                        wins += 1
                cur[w] = dict(obs=[], state=[], avail=[], la=[], act=[], active=[], rew=[])
                la_np[w] = 0.0
        obs_np, st_np, av_np = no, ns, na

    T_max = max(e["obs"].shape[0] for e in episodes)
    N = len(episodes)
    B = N * n_agents
    b_obs = np.zeros((T_max, N, n_agents, obs_dim), np.float32)
    b_st = np.zeros((T_max, N, n_agents, state_dim), np.float32)
    b_av = np.ones((T_max, N, n_agents, n_actions), np.float32)
    b_la = np.zeros((T_max, N, n_agents, n_actions), np.float32)
    b_act = np.zeros((T_max, N, n_agents), np.int64)
    b_actv = np.zeros((T_max, N, n_agents), np.float32)
    b_ret = np.zeros((T_max, N, n_agents), np.float32)
    for i, e in enumerate(episodes):
        L = e["obs"].shape[0]
        b_obs[:L, i] = e["obs"]; b_st[:L, i] = e["state"]; b_av[:L, i] = e["avail"]
        b_la[:L, i] = e["la"]; b_act[:L, i] = e["act"]; b_actv[:L, i] = e["active"]; b_ret[:L, i] = e["ret"]
    aid = np.broadcast_to(np.eye(n_agents, dtype=np.float32)[None, None], (T_max, N, n_agents, n_agents)).copy()

    model = EntityTransformerV41ActorCritic(obs_dim, state_dim, n_actions, n_agents, vec.race, hidden_dim=256, entity_dim=128).to(device)
    data = dict(
        obs=torch.as_tensor(b_obs.reshape(T_max, B, obs_dim), device=device),
        state=torch.as_tensor(b_st.reshape(T_max, B, state_dim), device=device),
        avail=torch.as_tensor(b_av.reshape(T_max, B, n_actions), device=device),
        la=torch.as_tensor(b_la.reshape(T_max, B, n_actions), device=device),
        aid=torch.as_tensor(aid.reshape(T_max, B, n_agents), device=device),
        act=torch.as_tensor(b_act.reshape(T_max, B), device=device),
        active=torch.as_tensor(b_actv.reshape(T_max, B), device=device),
        ret=torch.as_tensor(b_ret.reshape(T_max, B), device=device),
    )
    metrics = distill(model, data, n_agents, epochs=100, lr=1.0e-3, temperature=1.0, patience=10, seed=seed)
    # Clean sharp logit scale = 1.0 (no artificial flattening before anti-collapse PPO!)
    with torch.no_grad():
        model.actor_logit_scale.fill_(1.0)
    info = dict(**metrics, env_steps_used=int(total_steps), n_demo_episodes=N, demo_win_rate=round(wins / N, 4), elapsed_s=round(time.time() - t0, 1))
    model.save(ckpt_path, metadata=dict(skill_name="v41_bc_init", **info))
    save_json(log_path, info)
    print(f"[V4.1 BC] {N} eps ({total_steps} steps, teacher={wins/N*100:.1f}%), val_acc={metrics['validation_action_acc']*100:.1f}%", flush=True)
    return dict(ckpt_path=str(ckpt_path), **info)


def _bucket_win_rates(eval_res: Dict[str, Any]) -> Dict[str, tuple]:
    wins: Dict[str, int] = defaultdict(int)
    cnts: Dict[str, int] = defaultdict(int)
    for ep in eval_res.get("episodes", []):
        op = ep.get("opening_regime", {})
        bk = combat_bucket_key(op)
        cnts[bk] += 1
        wins[bk] += int(bool(ep.get("won", ep.get("battle_won", 0))))
    return {bk: (wins[bk], cnts[bk], wins[bk] / max(1, cnts[bk])) for bk in ALL_COMBAT_BUCKETS}


def _layout_wr(eval_res: Dict[str, Any], layout: str) -> float:
    eps = [e for e in eval_res.get("episodes", []) if e.get("opening_regime", {}).get("spawn_layout") == layout]
    if not eps:
        return 0.0
    return float(sum(int(bool(e.get("won", e.get("battle_won", 0)))) for e in eps) / len(eps))


def _write_v41_report(run_dir: Path, state: Dict[str, Any]) -> None:
    def _ev(p_str: Optional[str]) -> Optional[Dict[str, Any]]:
        if not p_str:
            return None
        p = Path(p_str)
        return _load_json(p) if p.exists() else None

    def _fmt(ev: Optional[Dict[str, Any]]) -> str:
        if ev is None:
            return "—"
        return f"{ev['wins']}/{ev['n']} (**{ev['win_rate']*100:.1f}%**, {ev['ci95'][0]*100:.1f}–{ev['ci95'][1]*100:.1f}%)"

    def _pair(a: Optional[Dict[str, Any]], b: Optional[Dict[str, Any]]) -> str:
        if a is None or b is None:
            return "—"
        assert_paired(a, b)
        ps = paired_stats(a, b)
        return f"+{ps['saved']}/−{ps['lost']} ({ps['net']:+d}, p={ps['p_value']:.4g})"

    lines = ["# BiCoSkill V4.1 主实验与四大机制验证报告（官方 SMACv2 `10gen_protoss` 5v5）\n"]
    lines.append(f"- **最后更新**：{time.strftime('%Y-%m-%d %H:%M:%S')}")
    lines.append("- **架构升级**：2-Layer Pre-LN Entity-Interaction Transformer Actor (`d=128, H=4, GRU=256`, 100% 局部观测) + Residual CTDE FP-Critic (`3.2×` 独立学习率) + Anti-Collapse PPO (`rollout=128`, 12-upd Critic Warmup, `ent=0.005→0.0005`, `target_kl=0.025`)")
    lines.append(f"- **总步数账本**：`{state.get('budget', {})}`\n")

    t1 = state.get("tier1", {}).get("regroup", {})
    if t1:
        e, m = t1.get("early", {}), t1.get("mature", {})
        lines.append("## 1. Tier-1 独立子技能能力曲线（原生胜负奖励 $=0$）\n")
        lines.append(
            f"- `regroup` (`K_early` 4K → `K_mature` 49K): "
            f"{e.get('skill_successes',0)}/{e.get('n',0)} ({e.get('skill_success_rate',0)*100:.1f}%) → "
            f"**{m.get('skill_successes',0)}/{m.get('n',0)} ({m.get('skill_success_rate',0)*100:.1f}%)** "
            f"(`{t1.get('note','')}`)\n"
        )

    lines.append("## 2. 全新未见确认面板 `confirm_test_300`（300 局）与全套 OOD / `6v6` 主结果\n")
    lines.append("| 方法 / 里程碑 | 真实步 | `confirm_test_300` (全新未见) | `test_in_dist_200` | `confirm_ood_spawn_150` | `confirm_ood_roster_150` | `confirm_6v6_150` |")
    lines.append("|---|---:|---|---|---|---|---|")
    for key, label, steps_s in [
        ("llm_only", "Fixed Prior (`LLM-Only`)", "0"),
        ("v41_bc", "V4.1 Transformer BC Init", str(state.get("budget", {}).get("bc_demo_steps", "~20K"))),
        ("fixed_upper_400k", "Exp-D: Fixed-Upper Lower-Only RL (400K)", "400K"),
        ("v41_full_400k", "**BiCoSkill V4.1 Full (400K 等预算)**", "400K"),
        ("v41_general_770k", "**BiCoSkill V4.1 General+RG (~770K)**", "~770K"),
        ("v41_full_1m", "**BiCoSkill V4.1 Full Co-Evolved (~1.0M)**", "~1.0M"),
    ]:
        rec = state.get("evals", {}).get(key, {})
        lines.append(
            f"| {label} | {steps_s} | {_fmt(_ev(rec.get('confirm_test_300')))} | "
            f"{_fmt(_ev(rec.get('test_in_dist_200')))} | {_fmt(_ev(rec.get('confirm_ood_spawn_150')))} | "
            f"{_fmt(_ev(rec.get('confirm_ood_roster_150')))} | {_fmt(_ev(rec.get('confirm_ood_scale_6v6_150')))} |"
        )
    lines.append("")

    m = state.get("mechanism_evals", {})
    if m:
        lines.append("## 3. 四项“下层驱动上层协同演化”核心机制验证（全部在全新 `confirm_test_300` 独立真跑 SC2）\n")
        e_ek = _ev(m.get("P_early__K_early"))
        e_em = _ev(m.get("P_early__K_mature"))
        e_mk = _ev(m.get("P_mature__K_early"))
        e_mm = _ev(m.get("P_mature__K_mature"))
        e_sh = _ev(m.get("P_shuffled__K_mature"))
        e_fx = _ev(state.get("evals", {}).get("fixed_upper_400k", {}).get("confirm_test_300"))
        e_cl = _ev(state.get("evals", {}).get("v41_full_400k", {}).get("confirm_test_300"))
        lines.append("### 3.1 真非退化 2×2 交叉矩阵（共同非空技能接口，四格全部独立执行）")
        lines.append(f"- `(P_early,  K_early )`: {_fmt(e_ek)}")
        lines.append(f"- `(P_early,  K_mature)`: {_fmt(e_em)}  *(固定旧上层、下层变强)*")
        lines.append(f"- `(P_mature, K_early )`: {_fmt(e_mk)}  *(固定旧下层、强行启用新上层)*")
        lines.append(f"- `(P_mature, K_mature)`: {_fmt(e_mm)}  *(完整下层能力 + 能力卡适应上层)*")
        if all(x is not None for x in (e_ek, e_em, e_mk, e_mm)):
            inter = round((e_mm["win_rate"] - e_em["win_rate"]) - (e_mk["win_rate"] - e_ek["win_rate"]), 4)
            lines.append(f"- **真实交互项 $\\Delta_{{\\text{{int}}}}$**: `{inter:+.4f}` (`{inter*100:+.2f}pp`)")
        lines.append("")
        lines.append("### 3.2 固定同一更新后技能库 $K_{\\text{mature}}$，同一上层规划器接收三类能力卡")
        lines.append(f"- **True $C_{{\\text{{mature}}}}$ (`P_mature`)**: {_fmt(e_mm)}")
        lines.append(f"- **Stale $C_{{\\text{{early}}}}$ (`P_early`)**: {_fmt(e_em)}  | `True − Stale`: **{_pair(e_em, e_mm)}**")
        lines.append(f"- **Shuffled $C_{{\\text{{shuf}}}}$ (`P_shuffled`)**: {_fmt(e_sh)}  | `True − Shuffled`: **{_pair(e_sh, e_mm)}**")
        lines.append("")
        lines.append("### 3.3 闭环训练过程干预（等 400K 真实预算）")
        lines.append(f"- **Fixed-Upper + Lower RL (400K)**: {_fmt(e_fx)}")
        lines.append(f"- **Bidirectional Closed-Loop (400K)**: {_fmt(e_cl)}  | `Closed-Loop − Fixed-Upper`: **{_pair(e_fx, e_cl)}**")
        lines.append("")

    if state.get("plan_rationales"):
        lines.append("## 4. 上层能力卡驱动的协调方案摘要\n")
        for k, r in state["plan_rationales"].items():
            lines.append(f"- `{k}`: `{r}`")
        lines.append("")

    (run_dir / "V41_REPORT.md").write_text("\n".join(lines), encoding="utf-8")
    save_json(run_dir / "v41_summary.json", state)


def run_v41(args: argparse.Namespace) -> None:
    run_dir = Path(args.run_dir)
    run_dir.mkdir(parents=True, exist_ok=True)
    eval_dir = run_dir / "evals"
    eval_dir.mkdir(parents=True, exist_ok=True)
    cards_dir = run_dir / "cards"
    cards_dir.mkdir(parents=True, exist_ok=True)
    skills_dir = run_dir / "skills"
    skills_dir.mkdir(parents=True, exist_ok=True)

    device = torch.device(args.device if torch.cuda.is_available() else "cpu")
    n_envs = int(args.n_envs)
    seed = int(args.seed)

    # Load frozen panels (100% shared with V4 for exact paired comparisons)
    dev_panel = load_frozen_panel(L15_PANEL_DIR / "dev_200.json")
    test200_panel = load_frozen_panel(L15_PANEL_DIR / "test_in_dist_200.json")
    v4_pdir = V4_DIR / "panels"
    confirm_panel = load_frozen_panel(v4_pdir / "confirm_test_300.json")
    confirm_sp = load_frozen_panel(v4_pdir / "confirm_ood_spawn_150.json")
    confirm_ro = load_frozen_panel(v4_pdir / "confirm_ood_roster_150.json")
    confirm_6v6 = load_frozen_panel(v4_pdir / "confirm_ood_scale_6v6_150.json")
    rg_tier1_panel = load_frozen_panel(v4_pdir / "tier1_regroup_64.json")

    state_path = run_dir / "v41_state.json"
    state: Dict[str, Any] = _load_json(state_path) if state_path.exists() else dict(
        seed=seed,
        budget={},
        tier1={},
        evals={},
        mechanism_evals={},
        plan_rationales={},
    )

    def _ckpt() -> None:
        save_json(state_path, state)
        _write_v41_report(run_dir, state)

    vec = OptionSubprocVecEnv(n_envs=n_envs, race="protoss", regime="in_dist", n_units=5, base_seed=seed * 200 + 7)
    try:
        # ------------------------------------------------------------------
        # Stage 0: Cached LLM-Only baseline (reuses V4 exact matched cache!)
        # ------------------------------------------------------------------
        empty_plan = plan_from_capability_card_v41({}, "P_empty")
        state["evals"].setdefault("llm_only", {})
        for pk, pnl in (
            ("confirm_test_300", confirm_panel),
            ("test_in_dist_200", test200_panel),
            ("confirm_ood_spawn_150", confirm_sp),
            ("confirm_ood_roster_150", confirm_ro),
        ):
            outp = eval_dir / f"{pk}__llm_only.json"
            fb = V4_DIR / "evals" / f"{pk}__llm_only.json"
            _eval_cached(vec, pnl, MultiSkillCoordinatorRunner({}, empty_plan, "protoss", n_envs, device), outp, f"LLM-Only/{pk}", fallback_cache=fb)
            state["evals"]["llm_only"][pk] = str(outp)
        _ckpt()

        # ------------------------------------------------------------------
        # Stage 1: V4.1 Entity-Interaction Transformer BC Init (logit_scale=1.0)
        # ------------------------------------------------------------------
        bc_info = _distill_v41_bc(vec, run_dir / "v41_bc", n_demos=300, seed=seed, device=device)
        bc_ckpt = Path(bc_info["ckpt_path"])
        bc_steps = int(bc_info["env_steps_used"])
        state["budget"]["bc_demo_steps"] = bc_steps

        m_bc, _ = load_v41_model(bc_ckpt, device)
        state["evals"].setdefault("v41_bc", {})
        for pk, pnl in (("dev_200", dev_panel), ("confirm_test_300", confirm_panel), ("test_in_dist_200", test200_panel)):
            outp = eval_dir / f"{pk}__v41_bc.json"
            _eval_cached(vec, pnl, MultiSkillCoordinatorRunner({"combat_general": m_bc}, empty_plan, "protoss", n_envs, device), outp, f"V4.1-BC/{pk}")
            state["evals"]["v41_bc"][pk] = str(outp)
        _ckpt()

        # ------------------------------------------------------------------
        # Stage 2: Tier-1 Independent Sub-Skill omega_regroup (native_reward=0)
        # ------------------------------------------------------------------
        rg_dir = skills_dir / "regroup"
        rg_early_ckpt = rg_dir / "model_step_4096.pt"
        rg_mature_ckpt = rg_dir / "model_final.pt"
        if not rg_mature_ckpt.exists():
            rg_env = RegroupOptionEnv(vec, min_init_dist=7.0)
            train_v41_ppo(
                rg_env, rg_dir, "v41_regroup", total_env_steps=49_152, regime="pure_reflect",
                seed=seed + 11, device=device, goal_dim=5, state_goal_dim=3,
                hidden_dim=192, entity_dim=96,
                kl_coef_start=0.0, entropy_coef_start=0.015, entropy_coef_end=0.002,
                actor_lr=4e-4, actor_lr_end=8e-5, critic_lr=8e-4, critic_lr_end=1e-4,
                clip_eps=0.20, target_kl=0.04, rollout_len=64, chunk_len=16, ppo_epochs=6,
                warmup_critic_updates=4, log_interval_updates=16, milestone_steps=[4096],
                contract_meta=dict(goal="low_damage_regroup", native_reward=0),
            )
        state["budget"]["regroup_steps"] = 49_152
        m_rg_early, _ = load_v41_model(rg_early_ckpt, device)
        m_rg_mat, _ = load_v41_model(rg_mature_ckpt, device)
        t1_rg_e_p = eval_dir / "t1_rg_early.json"
        t1_rg_m_p = eval_dir / "t1_rg_mature.json"
        t1_rg_e = _load_json(t1_rg_e_p) if t1_rg_e_p.exists() else evaluate_regroup_skill(vec, m_rg_early, rg_tier1_panel, device)
        t1_rg_m = _load_json(t1_rg_m_p) if t1_rg_m_p.exists() else evaluate_regroup_skill(vec, m_rg_mat, rg_tier1_panel, device)
        save_json(t1_rg_e_p, t1_rg_e)
        save_json(t1_rg_m_p, t1_rg_m)
        state["tier1"]["regroup"] = dict(
            early=t1_rg_e, mature=t1_rg_m,
            note=f"steps={t1_rg_m['mean_steps']}, hp={t1_rg_m['mean_health']*100:.1f}%, d12+={t1_rg_m.get('by_initial_spread',{}).get('dist_12_plus',{}).get('success_rate',0)*100:.1f}%",
        )
        print(f"[TIER-1 REGROUP] early={t1_rg_e['skill_success_rate']*100:.1f}% -> mature={t1_rg_m['skill_success_rate']*100:.1f}%", flush=True)
        _ckpt()

        # ------------------------------------------------------------------
        # Stage 3: Closed-Loop General Combat Policy (100% Aligned with Regroup!)
        # ------------------------------------------------------------------
        # Exact 400K equal-budget combat milestone: 400,000 - bc_steps - 49,152 (~331K combat steps!)
        ms_400k_combat = max(65_536, ((400_000 - bc_steps - 49_152) // 2048) * 2048)
        ms_600k_combat = 532_480
        cb_total_steps = 700_416  # 342 updates x 2048 steps (~770K total real steps)
        cb_dir = skills_dir / "combat_general"
        cb_final_ckpt = cb_dir / "model_final.pt"
        cb_400k_ckpt = cb_dir / f"model_step_{ms_400k_combat}.pt"
        cb_best_ckpt = cb_dir / "model_best_train.pt"
        if not cb_final_ckpt.exists():
            cb_env = V41CombatEnv(
                vec, regroup_model=m_rg_mat, device=device,
                vitality_potential_weight=1.0, early_contact_handover=True, regime_filter="all",
            )
            train_v41_ppo(
                cb_env, cb_dir, "v41_combat_general", total_env_steps=cb_total_steps, regime="in_dist",
                seed=seed + 31, device=device, init_ckpt=bc_ckpt, ref_ckpt=bc_ckpt,
                override_logit_scale=1.0,
                kl_coef_start=0.025, kl_end_frac=0.18,
                entropy_coef_start=0.005, entropy_coef_end=0.0005,
                actor_lr=2.5e-4, actor_lr_end=2.5e-5,
                critic_lr=8.0e-4, critic_lr_end=8.0e-5,
                clip_eps=0.15, target_kl=0.025,
                rollout_len=128, chunk_len=16, ppo_epochs=5, num_mini_batch=2,
                warmup_critic_updates=12, log_interval_updates=15,
                milestone_steps=[ms_400k_combat, ms_600k_combat],
                contract_meta=dict(goal="aligned_closed_loop_combat_general", regroup_active=True),
            )
            state["budget"]["combat_general_ledger"] = dict(
                combat_steps=cb_env.combat_steps, ms_400k_combat=ms_400k_combat,
                pre_option_steps=cb_env.pre_option_steps,
                total_real_before_specialist=bc_steps + 49_152 + cb_env.combat_steps + cb_env.pre_option_steps,
            )
        _ckpt()

        # Select better of final vs best_train strictly on dev_200 (zero test leakage!)
        m_cb_final, _ = load_v41_model(cb_final_ckpt, device)
        p_spread_rg = plan_from_capability_card_v41(
            dict(regroup=dict(tier1_success_rate=0.95, dev_marginal_spread_delta=0.1, dev_marginal_compact_delta=-0.1, dist_12_plus_success=0.9)),
            "P_probe_rg_spread",
        )
        ev_dev_gen_final = _eval_cached(
            vec, dev_panel,
            MultiSkillCoordinatorRunner({"regroup": m_rg_mat, "combat_general": m_cb_final}, p_spread_rg, "protoss", n_envs, device),
            eval_dir / "dev_200__gen_final_rg.json", "Dev(GenFinal+RG)",
        )
        chosen_gen_ckpt = cb_final_ckpt
        if cb_best_ckpt.exists():
            m_cb_best, _ = load_v41_model(cb_best_ckpt, device)
            ev_dev_gen_best = _eval_cached(
                vec, dev_panel,
                MultiSkillCoordinatorRunner({"regroup": m_rg_mat, "combat_general": m_cb_best}, p_spread_rg, "protoss", n_envs, device),
                eval_dir / "dev_200__gen_best_rg.json", "Dev(GenBest+RG)",
            )
            if ev_dev_gen_best["win_rate"] > ev_dev_gen_final["win_rate"]:
                chosen_gen_ckpt = cb_best_ckpt
                print(f"[DEV SELECT] Using model_best_train.pt ({ev_dev_gen_best['win_rate']*100:.1f}% > {ev_dev_gen_final['win_rate']*100:.1f}%)", flush=True)
        state["chosen_general_ckpt"] = str(chosen_gen_ckpt)
        m_cb_gen, _ = load_v41_model(chosen_gen_ckpt, device)
        _ckpt()

        # ------------------------------------------------------------------
        # Stage 4: Upper-Mandated Targeted Specialist Exploration (Weak Regimes!)
        # ------------------------------------------------------------------
        sp_steps = 245_760  # 120 updates x 2048 steps (~246K steps -> total ~1.0M)
        sp_dir = skills_dir / "combat_specialist"
        sp_final_ckpt = sp_dir / "model_final.pt"
        if not sp_final_ckpt.exists():
            sp_env = V41CombatEnv(
                vec, regroup_model=m_rg_mat, device=device,
                vitality_potential_weight=1.8, early_contact_handover=True, regime_filter="weak_ranged_bal",
            )
            train_v41_ppo(
                sp_env, sp_dir, "v41_combat_specialist", total_env_steps=sp_steps, regime="in_dist",
                seed=seed + 41, device=device, init_ckpt=chosen_gen_ckpt, ref_ckpt=chosen_gen_ckpt,
                override_logit_scale=1.0,
                kl_coef_start=0.020, kl_end_frac=0.25,
                entropy_coef_start=0.0025, entropy_coef_end=0.0003,
                actor_lr=1.2e-4, actor_lr_end=1.5e-5,
                critic_lr=4.0e-4, critic_lr_end=4.0e-5,
                clip_eps=0.12, target_kl=0.020,
                rollout_len=128, chunk_len=16, ppo_epochs=5, num_mini_batch=2,
                warmup_critic_updates=4, log_interval_updates=15,
                contract_meta=dict(goal="weak_regime_ranged_balanced_specialist", regime_filter="weak_ranged_bal"),
            )
            state["budget"]["combat_specialist_ledger"] = dict(
                combat_steps=sp_env.combat_steps, pre_option_steps=sp_env.pre_option_steps,
            )
        m_cb_spec, _ = load_v41_model(sp_final_ckpt, device)
        _ckpt()

        # ------------------------------------------------------------------
        # Stage 5: Exp-D Fixed-Upper Lower-Only RL (400K equal-budget control)
        # ------------------------------------------------------------------
        fx_steps = max(65_536, ((400_000 - bc_steps) // 2048) * 2048)  # ~381K combat steps
        fx_dir = run_dir / "ablations" / "fixed_upper_400k"
        fx_ckpt = fx_dir / "model_final.pt"
        if not fx_ckpt.exists():
            fx_env = V41CombatEnv(vec, regroup_model=None, device=device, vitality_potential_weight=1.0, regime_filter="all")
            train_v41_ppo(
                fx_env, fx_dir, "v41_fixed_upper_400k", total_env_steps=fx_steps, regime="in_dist",
                seed=seed + 51, device=device, init_ckpt=bc_ckpt, ref_ckpt=bc_ckpt,
                override_logit_scale=1.0,
                kl_coef_start=0.025, kl_end_frac=0.18,
                entropy_coef_start=0.005, entropy_coef_end=0.0005,
                actor_lr=2.5e-4, actor_lr_end=2.5e-5,
                critic_lr=8.0e-4, critic_lr_end=8.0e-5,
                clip_eps=0.15, target_kl=0.025,
                rollout_len=128, chunk_len=16, ppo_epochs=5, num_mini_batch=2,
                warmup_critic_updates=12, log_interval_updates=15,
                contract_meta=dict(goal="exp_d_fixed_upper_lower_rl_400k"),
            )
            state["budget"]["fixed_upper_400k_steps"] = bc_steps + fx_steps
        m_fx_400k, _ = load_v41_model(fx_ckpt, device)
        _ckpt()

        # ------------------------------------------------------------------
        # Stage 6: Dev-200 Capability Cards & Unified Upper Plans (Zero Test Leakage!)
        # ------------------------------------------------------------------
        p_rg_all = dict(empty_plan, plan_id="P_probe_rg_all", regroup=dict(empty_plan["regroup"], enabled=True, allowed_layouts=["spread", "compact"], max_dist=99.0))
        p_spec_all = dict(p_spread_rg, plan_id="P_probe_spec", combat_routing={"default": "combat_specialist"})

        dev_base = _eval_cached(
            vec, dev_panel, MultiSkillCoordinatorRunner({"combat_general": m_cb_gen}, empty_plan, "protoss", n_envs, device),
            eval_dir / "dev_200__gen_combat_only.json", "Dev(GenCombatOnly)",
        )
        dev_rg_all = _eval_cached(
            vec, dev_panel, MultiSkillCoordinatorRunner({"regroup": m_rg_mat, "combat_general": m_cb_gen}, p_rg_all, "protoss", n_envs, device),
            eval_dir / "dev_200__gen_plus_rg_all.json", "Dev(Gen+RG_all)",
        )
        dev_gen_rg = _eval_cached(
            vec, dev_panel, MultiSkillCoordinatorRunner({"regroup": m_rg_mat, "combat_general": m_cb_gen}, p_spread_rg, "protoss", n_envs, device),
            eval_dir / "dev_200__gen_plus_rg_spread.json", "Dev(Gen+RG_spread)",
        )
        dev_spec_rg = _eval_cached(
            vec, dev_panel, MultiSkillCoordinatorRunner({"regroup": m_rg_mat, "combat_specialist": m_cb_spec}, p_spec_all, "protoss", n_envs, device),
            eval_dir / "dev_200__spec_plus_rg_spread.json", "Dev(Spec+RG_spread)",
        )

        # Compute per-bucket specialist deltas strictly on dev_200
        b_gen = _bucket_win_rates(dev_gen_rg)
        b_spec = _bucket_win_rates(dev_spec_rg)
        bucket_deltas = {bk: round(b_spec[bk][2] - b_gen[bk][2], 4) for bk in ALL_COMBAT_BUCKETS}
        bucket_counts = {bk: int(b_gen[bk][1]) for bk in ALL_COMBAT_BUCKETS}

        card_early = dict(
            card_mode="stale_early",
            regroup=dict(
                tier1_success_rate=t1_rg_e["skill_success_rate"],
                dist_12_plus_success=t1_rg_e.get("by_initial_spread", {}).get("dist_12_plus", {}).get("success_rate", 0.0),
                dev_marginal_spread_delta=-0.05,
                dev_marginal_compact_delta=-0.05,
            ),
            combat_specialist=dict(available=False, bucket_deltas={bk: 0.0 for bk in ALL_COMBAT_BUCKETS}, bucket_counts=bucket_counts),
        )
        card_mature = dict(
            card_mode="true_empirical",
            regroup=dict(
                tier1_success_rate=t1_rg_m["skill_success_rate"],
                dist_12_plus_success=t1_rg_m.get("by_initial_spread", {}).get("dist_12_plus", {}).get("success_rate", 0.0),
                dev_marginal_spread_delta=round(_layout_wr(dev_rg_all, "spread") - _layout_wr(dev_base, "spread"), 4),
                dev_marginal_compact_delta=round(_layout_wr(dev_rg_all, "compact") - _layout_wr(dev_base, "compact"), 4),
            ),
            combat_specialist=dict(available=True, bucket_deltas=bucket_deltas, bucket_counts=bucket_counts),
        )
        card_shuffled = make_shuffled_capability_card_v41(card_mature)
        save_json(cards_dir / "card_early.json", card_early)
        save_json(cards_dir / "card_mature.json", card_mature)
        save_json(cards_dir / "card_shuffled.json", card_shuffled)

        P_early = plan_from_capability_card_v41(card_early, "P_early", reset_gru_on_handover=False, early_contact_handover=True)
        P_mature = plan_from_capability_card_v41(card_mature, "P_mature", reset_gru_on_handover=False, early_contact_handover=True)
        P_shuffled = plan_from_capability_card_v41(card_shuffled, "P_shuffled", reset_gru_on_handover=False, early_contact_handover=True)
        save_json(cards_dir / "plan_P_early.json", P_early)
        save_json(cards_dir / "plan_P_mature.json", P_mature)
        save_json(cards_dir / "plan_P_shuffled.json", P_shuffled)

        state["plan_rationales"] = {
            "P_early": P_early["rationale"],
            "P_mature": P_mature["rationale"],
            "P_shuffled": P_shuffled["rationale"],
        }
        print("[V4.1 UPPER PLANS GENERATED]", flush=True)
        for k, r in state["plan_rationales"].items():
            print(f"  {k} -> {r}", flush=True)
        _ckpt()

        # ------------------------------------------------------------------
        # Stage 7: Four Core Mechanism Proofs on Strictly Unseen confirm_test_300
        # ------------------------------------------------------------------
        K_early = dict(regroup=m_rg_early, combat_general=m_bc, combat_specialist=m_bc)
        K_mature = dict(regroup=m_rg_mat, combat_general=m_cb_gen, combat_specialist=m_cb_spec)
        K_gen_only = dict(regroup=m_rg_mat, combat_general=m_cb_gen)
        m_cb_400k, _ = load_v41_model(cb_400k_ckpt, device)
        K_400k = dict(regroup=m_rg_mat, combat_general=m_cb_400k)

        for tag, pl, sk in [
            ("P_early__K_early", P_early, K_early),
            ("P_early__K_mature", P_early, K_mature),
            ("P_mature__K_early", P_mature, K_early),
            ("P_mature__K_mature", P_mature, K_mature),
            ("P_shuffled__K_mature", P_shuffled, K_mature),
        ]:
            outp = eval_dir / f"confirm_test_300__{tag}.json"
            _eval_cached(vec, confirm_panel, MultiSkillCoordinatorRunner(sk, pl, "protoss", n_envs, device), outp, f"MECH({tag})/confirm_300")
            state["mechanism_evals"][tag] = str(outp)
            _ckpt()

        # Main panels across milestones & controls
        for key, sk, pl in [
            ("fixed_upper_400k", dict(combat_general=m_fx_400k), P_early),
            ("v41_full_400k", K_400k, P_mature),
            ("v41_general_770k", K_gen_only, P_mature),
            ("v41_full_1m", K_mature, P_mature),
        ]:
            state["evals"].setdefault(key, {})
            for pk, pnl in (
                ("confirm_test_300", confirm_panel),
                ("test_in_dist_200", test200_panel),
                ("confirm_ood_spawn_150", confirm_sp),
                ("confirm_ood_roster_150", confirm_ro),
            ):
                if key == "v41_full_1m" and pk == "confirm_test_300":
                    state["evals"][key][pk] = state["mechanism_evals"]["P_mature__K_mature"]
                    continue
                outp = eval_dir / f"{pk}__{key}.json"
                _eval_cached(vec, pnl, MultiSkillCoordinatorRunner(sk, pl, "protoss", n_envs, device), outp, f"{key}/{pk}")
                state["evals"][key][pk] = str(outp)
            _ckpt()
    finally:
        vec.close()

    # Zero-shot 6v6 on confirm_ood_scale_6v6_150
    vec6 = OptionSubprocVecEnv(n_envs=12, race="protoss", regime="in_dist", n_units=6, base_seed=seed * 200 + 666)
    try:
        P_early = _load_json(cards_dir / "plan_P_early.json")
        P_mature = _load_json(cards_dir / "plan_P_mature.json")
        p_spread_rg = plan_from_capability_card_v41(
            dict(regroup=dict(tier1_success_rate=0.95, dev_marginal_spread_delta=0.1, dev_marginal_compact_delta=-0.1, dist_12_plus_success=0.9)),
            "P_probe_rg_spread",
        )
        for key, sk, pl in [
            ("llm_only", {}, P_early),
            ("fixed_upper_400k", dict(combat_general=m_fx_400k), P_early),
            ("v41_full_400k", K_400k, P_mature),
            ("v41_full_1m", K_mature, P_mature),
        ]:
            outp = eval_dir / f"confirm_ood_scale_6v6_150__{key}.json"
            fb = (V4_DIR / "evals" / "confirm_ood_scale_6v6_150__llm_only.json") if key == "llm_only" else None
            _eval_cached(vec6, confirm_6v6, MultiSkillCoordinatorRunner(sk, pl, "protoss", 12, device), outp, f"{key}/6v6_150", fallback_cache=fb)
            state["evals"][key]["confirm_ood_scale_6v6_150"] = str(outp)
        _ckpt()
    finally:
        vec6.close()

    print(f"[V4.1 COMPLETE] Report at {run_dir / 'V41_REPORT.md'}", flush=True)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--run-dir", type=str, default=str(V41_DIR))
    parser.add_argument("--n-envs", type=int, default=16)
    parser.add_argument("--seed", type=int, default=101)
    parser.add_argument("--device", type=str, default="cuda")
    args = parser.parse_args()
    run_v41(args)


if __name__ == "__main__":
    main()
