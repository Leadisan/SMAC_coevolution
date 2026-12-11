"""Strict zero-leakage structural OOD training and zero-shot generalization runner (Claim C3).

Enforces pre-training structural holdouts (NEVER reuses full-distribution main checkpoints for
OOD-Roster or OOD-Spawn!):
  1. ood_roster : Train strictly on rare_count <= 1 (train_ood_roster); zero-shot eval on rare_count >= 2.
  2. ood_spawn  : Train strictly on reflect spawns (train_reflect); zero-shot eval on surrounded spawns.
  3. ood_scale  : Load any 5v5 EntityCTDEActorCritic checkpoint (or skill library + planner JSON) and
                  zero-shot evaluate on frozen 6v6 / 8v8 panels with RequestRestartGame.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any, Dict, Optional

import torch

from .config import RACE_META, configure_runtime

configure_runtime()

from .networks import (
    HierarchicalSkillRunner,
    LLMOnlyPolicyRunner,
    RecurrentCTDEActorCritic,
    SinglePolicyRunner,
)
from .ppo_trainer import collect_and_distill_llm_prior, train_mappo_skill
from .protocol import save_json, validate_panel
from .vec_env import SubprocSMACVecEnv, generate_frozen_panel, load_frozen_panel


def assert_ood_disjoint(study: str, race: str, test_panel: Dict[str, Any]) -> Dict[str, Any]:
    """Verify strict structural zero-leakage between a study's training filter and its frozen OOD test panel."""
    validate_panel(test_panel)
    cases = test_panel["cases"]
    rare_unit = RACE_META[race]["rare_unit"]

    if study == "ood_roster":
        for idx, c in enumerate(cases):
            team = c["reset_config"]["team_gen"]["ally_team"]
            rare_cnt = sum(1 for u in team if u == rare_unit)
            if rare_cnt < 2:
                raise ValueError(f"OOD-Roster violation at case {idx}: rare_count={rare_cnt} < 2")
        return {"study": study, "n_cases": len(cases), "train_filter": "rare_count <= 1", "test_filter": "rare_count >= 2", "disjoint_verified": True}

    if study == "ood_spawn":
        for idx, c in enumerate(cases):
            if c.get("geometry") != "surrounded":
                raise ValueError(f"OOD-Spawn violation at case {idx}: geometry={c.get('geometry')!r} != 'surrounded'")
        return {"study": study, "n_cases": len(cases), "train_filter": "geometry == 'reflect'", "test_filter": "geometry == 'surrounded'", "disjoint_verified": True}

    if study == "ood_scale":
        n_units = int(test_panel.get("n_units", len(cases[0]["reset_config"]["team_gen"]["ally_team"])))
        if n_units <= 5:
            raise ValueError(f"OOD-Scale requires target n_units > 5, got {n_units}")
        for idx, c in enumerate(cases):
            if len(c["reset_config"]["team_gen"]["ally_team"]) != n_units:
                raise ValueError(f"OOD-Scale unit count mismatch at case {idx}")
        return {"study": study, "n_cases": len(cases), "train_units": 5, "test_units": n_units, "disjoint_verified": True}

    raise ValueError(f"Unsupported OOD study: {study}")


def run_ood_train_and_eval(
    study: str,
    race: str,
    out_dir: Path,
    total_steps: int,
    n_envs: int,
    seed: int,
    arch: str,
    device_str: str,
    use_llm_prior_bc: bool = False,
    demo_episodes: int = 200,
    test_panel_path: Optional[Path] = None,
    test_n: int = 120,
) -> Dict[str, Any]:
    if study not in ("ood_roster", "ood_spawn"):
        raise ValueError(f"Use run_ood_scale_eval for study={study}")

    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    train_regime = "train_ood_roster" if study == "ood_roster" else "train_reflect"
    test_regime = "ood_roster" if study == "ood_roster" else "ood_spawn_surrounded"

    if test_panel_path is not None and Path(test_panel_path).exists():
        test_panel = load_frozen_panel(Path(test_panel_path))
    else:
        p_path = out_dir / f"{study}_test_{test_n}.json"
        test_panel = generate_frozen_panel(
            p_path,
            race=race,
            regime=test_regime,
            n_episodes=test_n,
            seed=880_000 + (0 if study == "ood_roster" else 50_000),
            n_units=5,
            study="generalization",
            suite=study,
        )
    disjoint_audit = assert_ood_disjoint(study, race, test_panel)

    # Also build an in-distribution (matched training filter) reference panel
    in_panel = generate_frozen_panel(
        out_dir / f"{study}_in_filter_{test_n}.json",
        race=race,
        regime=train_regime,
        n_episodes=test_n,
        seed=890_000 + (0 if study == "ood_roster" else 50_000),
        n_units=5,
        study="generalization",
        suite="in_dist_test",
    )

    device = torch.device(device_str if (device_str != "cuda" or torch.cuda.is_available()) else "cpu")
    vec = SubprocSMACVecEnv(n_envs=n_envs, race=race, regime=train_regime, n_units=5, base_seed=seed * 131)
    try:
        init_ckpt = None
        demo_steps = 0
        if use_llm_prior_bc:
            bc = collect_and_distill_llm_prior(
                vec,
                out_dir / "filtered_bc_init",
                n_demo_episodes=demo_episodes,
                regime=train_regime,
                seed=seed + 13,
                device=device,
                arch=arch,
                bc_epochs=100,
                bc_lr=2e-3,
            )
            init_ckpt = Path(bc["ckpt_path"])
            demo_steps = int(bc["env_steps_used"])

        rl_steps = max(n_envs, ((int(total_steps) - demo_steps) // n_envs) * n_envs)
        tr = train_mappo_skill(
            vec_env=vec,
            save_dir=out_dir / "policy",
            skill_name=f"{study}_{arch}_s{seed}",
            total_env_steps=rl_steps,
            regime=train_regime,
            seed=seed,
            device=device,
            init_ckpt=init_ckpt,
            lr=3e-4 if init_ckpt else 5e-4,
            lr_end=3e-5,
            entropy_coef=0.02,
            warmup_critic_updates=4 if init_ckpt else 0,
            arch=arch,
        )
        model, _ = RecurrentCTDEActorCritic.load(Path(tr["ckpt_path"]), device)
        in_res = vec.evaluate_panel(in_panel, SinglePolicyRunner(model, n_envs, device), deterministic=True, strict_restart=True)
        ood_res = vec.evaluate_panel(test_panel, SinglePolicyRunner(model, n_envs, device), deterministic=True, strict_restart=True)
        llm_ood = vec.evaluate_panel(test_panel, LLMOnlyPolicyRunner(race=race, n_agents=5), deterministic=True, strict_restart=True)
    finally:
        vec.close()

    summary = {
        "study": study,
        "race": race,
        "arch": arch,
        "seed": int(seed),
        "train_regime": train_regime,
        "demo_steps": demo_steps,
        "rl_steps": int(tr["meta"]["env_steps_trained"]),
        "total_real_steps": demo_steps + int(tr["meta"]["env_steps_trained"]),
        "ckpt_path": tr["ckpt_path"],
        "disjoint_audit": disjoint_audit,
        "in_filter_win_rate": in_res["win_rate"],
        "ood_win_rate": ood_res["win_rate"],
        "ood_drop": round(in_res["win_rate"] - ood_res["win_rate"], 4),
        "llm_only_ood_win_rate": llm_ood["win_rate"],
    }
    save_json(out_dir / "eval_in_filter.json", in_res)
    save_json(out_dir / "eval_ood.json", ood_res)
    save_json(out_dir / "eval_llm_only_ood.json", llm_ood)
    save_json(out_dir / "ood_summary.json", summary)
    return summary


def run_ood_scale_eval(
    race: str,
    target_units: int,
    out_dir: Path,
    ckpt_path: Optional[Path] = None,
    coev_state_path: Optional[Path] = None,
    planner_json_path: Optional[Path] = None,
    panel_path: Optional[Path] = None,
    n_episodes: int = 100,
    n_envs: int = 8,
    device_str: str = "cuda",
) -> Dict[str, Any]:
    """Zero-shot 5v5 -> 6v6/8v8 evaluation for a single Entity checkpoint or a Hierarchical Skill Library."""
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    if panel_path is not None and Path(panel_path).exists():
        panel = load_frozen_panel(Path(panel_path))
    else:
        panel = generate_frozen_panel(
            out_dir / f"ood_scale_{target_units}v{target_units}_{n_episodes}.json",
            race=race,
            regime="in_dist",
            n_episodes=n_episodes,
            seed=940_000 + target_units * 1000,
            n_units=target_units,
            study="generalization",
            suite=f"ood_scale_{target_units}v{target_units}",
        )
    disjoint_audit = assert_ood_disjoint("ood_scale", race, panel)

    device = torch.device(device_str if (device_str != "cuda" or torch.cuda.is_available()) else "cpu")
    vec = SubprocSMACVecEnv(n_envs=n_envs, race=race, regime="in_dist", n_units=target_units, base_seed=945_000)
    try:
        if coev_state_path is not None and planner_json_path is not None:
            state = json.loads(Path(coev_state_path).read_text(encoding="utf-8"))
            planner = json.loads(Path(planner_json_path).read_text(encoding="utf-8"))
            skills = {}
            for sid, rec in state["skills"].items():
                m, _ = RecurrentCTDEActorCritic.load(Path(rec["ckpt_path"]), device)
                skills[sid] = m
            runner = HierarchicalSkillRunner(skills, planner, race, n_envs, device)
            label = f"hierarchical_{target_units}v{target_units}"
        elif ckpt_path is not None:
            model, _ = RecurrentCTDEActorCritic.load(Path(ckpt_path), device)
            runner = SinglePolicyRunner(model, n_envs, device)
            label = f"single_{target_units}v{target_units}"
        else:
            raise ValueError("Provide either --ckpt or (--coev-state and --planner-json)")

        res = vec.evaluate_panel(panel, runner, deterministic=True, strict_restart=True)
        llm_res = vec.evaluate_panel(panel, LLMOnlyPolicyRunner(race=race, n_agents=target_units), deterministic=True, strict_restart=True)
    finally:
        vec.close()

    summary = {
        "study": "ood_scale",
        "label": label,
        "race": race,
        "target_units": int(target_units),
        "disjoint_audit": disjoint_audit,
        "win_rate": res["win_rate"],
        "wins": res["wins"],
        "n": res["n"],
        "ci95": res["ci95"],
        "llm_only_win_rate": llm_res["win_rate"],
    }
    save_json(out_dir / f"eval_{label}.json", res)
    save_json(out_dir / f"eval_llm_only_{target_units}v{target_units}.json", llm_res)
    save_json(out_dir / f"summary_{label}.json", summary)
    return summary


def main() -> None:
    ap = argparse.ArgumentParser(description="Strict zero-leakage OOD runner (OOD-Roster, OOD-Spawn, OOD-Scale)")
    ap.add_argument("--study", choices=["ood_roster", "ood_spawn", "ood_scale"], required=True)
    ap.add_argument("--race", choices=["protoss", "terran", "zerg"], default="protoss")
    ap.add_argument("--out-dir", type=Path, required=True)
    ap.add_argument("--total-steps", type=int, default=200_000)
    ap.add_argument("--n-envs", type=int, default=12)
    ap.add_argument("--seed", type=int, default=101)
    ap.add_argument("--arch", choices=["entity", "flat"], default="entity")
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--use-llm-prior-bc", action="store_true")
    ap.add_argument("--demo-episodes", type=int, default=200)
    ap.add_argument("--panel", type=Path, default=None)
    ap.add_argument("--test-n", type=int, default=120)
    ap.add_argument("--target-units", type=int, default=6)
    ap.add_argument("--ckpt", type=Path, default=None)
    ap.add_argument("--coev-state", type=Path, default=None)
    ap.add_argument("--planner-json", type=Path, default=None)
    args = ap.parse_args()

    if args.study == "ood_scale":
        out = run_ood_scale_eval(
            race=args.race,
            target_units=args.target_units,
            out_dir=args.out_dir,
            ckpt_path=args.ckpt,
            coev_state_path=args.coev_state,
            planner_json_path=args.planner_json,
            panel_path=args.panel,
            n_episodes=args.test_n,
            n_envs=args.n_envs,
            device_str=args.device,
        )
    else:
        out = run_ood_train_and_eval(
            study=args.study,
            race=args.race,
            out_dir=args.out_dir,
            total_steps=args.total_steps,
            n_envs=args.n_envs,
            seed=args.seed,
            arch=args.arch,
            device_str=args.device,
            use_llm_prior_bc=args.use_llm_prior_bc,
            demo_episodes=args.demo_episodes,
            test_panel_path=args.panel,
            test_n=args.test_n,
        )
    print(json.dumps(out, indent=2), flush=True)


if __name__ == "__main__":
    main()
