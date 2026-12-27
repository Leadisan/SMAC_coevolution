"""Sequential Official MARL Baselines Suite for BiCoSkill V5.3 (Matched Sealed Panels).

Strictly respects `baselines/resource_gate.py` (runs ONLY sequentially with zero concurrent SC2)
and NEVER modifies any frozen file in `baselines/` or `baselines/repos/`.

Trains and evaluates on the EXACT SAME sealed V5.3 panels (`blind_300`, `ood_spawn_150`, `ood_roster_150`):
  1. Existing checkpoints (fast anchor): MAPPO 401K, QMIX 300K, DMAWM 55K
  2. Official QMIX  1,005,000 steps (seed=101, 8 workers) -> evaluates BOTH ~400K and ~1.0M checkpoints
  3. Official MAPPO 1,005,000 steps (seed=101, 8 workers) -> evaluates ~1.0M checkpoint
  4. Official DMAWM (ICML 2026) FULL 405,000 real env steps (seed=101, 8 workers) -> evaluates ~405K checkpoint

After every completed baseline, regenerates `MASTER_REPORT.md` and `master_comparison.json`
with exact paired McNemar p-values against BiCoSkill V5.3 (417K) and BiCoSkill V5.3 (1.01M).
"""
from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

from paper_coev.coev_v52b.stats import compare
from paper_coev.coev_v53.study_v53 import DIR, read, wilson_ci
from paper_coev.config import ROOT
from paper_coev.protocol import assert_paired, save_json

VENV_PY = ROOT / "baselines/.venv-marl/bin/python"
LAUNCH_BASE = ROOT / "baselines/launch_baseline.py"
LAUNCH_RECENT = ROOT / "baselines/launch_recent.py"
EVAL_OFFICIAL = ROOT / "baselines/eval_official_on_panel.py"

EXISTING_MAPPO_401K = ROOT / "baselines/runs/l15_protoss_v2_s101/mappo_s101_405k/models/mappo_101/401499"
EXISTING_QMIX_300K = ROOT / "baselines/runs/l14_protoss_400k_s101/qmix_s101/models/qmix_101/300558"
EXISTING_DMAWM_55K = ROOT / "paper_coev/runs/bicoskill_v3_main_s101/external_baselines/dmawm_s101/ckpt"


def clean_env() -> Dict[str, str]:
    env = os.environ.copy()
    env.update(
        PYTHONDONTWRITEBYTECODE="1",
        WANDB_MODE="disabled",
        OMP_NUM_THREADS="1",
        MKL_NUM_THREADS="1",
        OPENBLAS_NUM_THREADS="1",
        TMPDIR=str(ROOT / "paper_coev/.tmp"),
        XDG_CACHE_HOME=str(ROOT / "paper_coev/.cache"),
    )
    for k in list(env):
        if k.lower() in ("http_proxy", "https_proxy", "all_proxy"):
            env.pop(k)
    return env


def run_cmd(cmd: List[str], log_path: Path, tag: str) -> None:
    log_path.parent.mkdir(parents=True, exist_ok=True)
    print(f"[BASELINES] START {tag}: {' '.join(cmd)}", flush=True)
    t0 = time.monotonic()
    with log_path.open("w", encoding="utf-8") as lf:
        proc = subprocess.run(cmd, cwd=str(ROOT), env=clean_env(), stdout=lf, stderr=subprocess.STDOUT)
    dt = time.monotonic() - t0
    if proc.returncode != 0:
        raise RuntimeError(f"{tag} failed with exit code {proc.returncode}; see {log_path}")
    print(f"[BASELINES] DONE {tag} in {dt/60.0:.1f} min", flush=True)
    # Give SC2 child processes a moment to exit completely before next resource_gate check
    time.sleep(6)


def find_pymarl_ckpt(train_dir: Path, alg: str, seed: int, target_step: Optional[int] = None) -> Tuple[int, Path]:
    """Find saved PyMARL2/MAPPO step checkpoint nearest target_step (or max if target_step is None)."""
    models_root = train_dir / "models" / f"{alg}_{seed}"
    if not models_root.exists():
        # Fallback: search any subdir under models/
        cands = [d for d in (train_dir / "models").glob("*/*") if d.is_dir() and d.name.isdigit()]
    else:
        cands = [d for d in models_root.iterdir() if d.is_dir() and d.name.isdigit()]
    if not cands:
        raise FileNotFoundError(f"No numeric checkpoint dirs under {train_dir / 'models'}")
    numbered = sorted(((int(d.name), d) for d in cands), key=lambda x: x[0])
    if target_step is None:
        return numbered[-1]
    return min(numbered, key=lambda x: abs(x[0] - target_step))


def eval_ckpt(
    alg: str,
    ckpt: Path,
    panel_path: Path,
    out_json: Path,
    log_path: Path,
    device: str = "0",
) -> Dict[str, Any]:
    if out_json.exists():
        d = read(out_json)
        print(f"[BASELINES] CACHED {out_json.name}: {d['wins']}/{d['n']} ({d['win_rate']*100:.1f}%)", flush=True)
        return d
    cmd = [
        str(VENV_PY),
        "-B",
        str(EVAL_OFFICIAL),
        "--algorithm",
        alg,
        "--checkpoint",
        str(ckpt),
        "--panel",
        str(panel_path),
        "--output",
        str(out_json),
        "--device",
        str(device),
    ]
    run_cmd(cmd, log_path, f"eval_{out_json.stem}")
    d = read(out_json)
    print(f"[BASELINES] RESULT {out_json.name}: {d['wins']}/{d['n']} ({d['win_rate']*100:.1f}%)", flush=True)
    return d


def render_master_report(run_dir: Path = DIR) -> None:
    """Merge V5.3 BiCoSkill results + all completed official MARL baselines on blind_300 & OOD panels."""
    b_dir = run_dir / "official_baselines"
    evals_dir = b_dir / "evals"
    v53_res_path = run_dir / "v53_results.json"
    if not v53_res_path.exists():
        return
    v53 = read(v53_res_path)
    lock = read(run_dir / "test_lock.json")

    def _load_v53_blind(label: str) -> Dict[str, Any]:
        if label == "llm_only_dsl":
            return read(run_dir / "blind/blind_300/llm_only_dsl.json")
        src = lock["source"][label]
        return read(run_dir / "blind/blind_300" / f"{src}.json")

    g_r3 = _load_v53_blind("guided_r3_route")
    g_r7 = _load_v53_blind("guided_r7_route")

    baseline_specs = [
        ("official_mappo_401k", "Official MAPPO (401K)", 401_499),
        ("official_mappo_1m", "Official MAPPO (1.0M)", 1_005_000),
        ("official_qmix_300k", "Official QMIX (300K, L-14)", 300_558),
        ("official_qmix_400k", "Official QMIX (400K)", 400_000),
        ("official_qmix_1m", "Official QMIX (1.0M)", 1_005_000),
        ("official_dmawm_55k", "Official DMAWM (55K, truncated ref)", 55_002),
        ("official_dmawm_405k", "Official DMAWM (ICML'26, Full 405K)", 405_000),
    ]

    official_rows: Dict[str, Any] = {}
    L: List[str] = []
    L.append("# BiCoSkill V5.3 + 全量官方强 MARL 基线同面板统一对比总表\n")
    L.append(f"- **严格配对 5v5 未见盲测面板**：`v53_blind_test_300` (`n=300`, `sha256={lock['panels']['blind_300'][:12]}`)")
    L.append(f"- **OOD 面板**：`ood_spawn_150` (`{lock['panels']['ood_spawn_150'][:12]}`), `ood_roster_150` (`{lock['panels']['ood_roster_150'][:12]}`), 零样本 `6v6_150` (`{lock['panels']['blind_6v6_150'][:12]}`)\n")

    L.append("## 1. 官方 MARL 基线 vs BiCoSkill V5.3（同封存 `v53_blind_test_300` 严格配对）")
    L.append("| 方法 | 训练步 | `blind_test_300` | `ood_spawn_150` | `ood_roster_150` | BiCoSkill 417K 优势 ($p$) | BiCoSkill 1.01M 优势 ($p$) |")
    L.append("|---|---:|---|---|---|---|---|")

    for key, label, steps in baseline_specs:
        p300 = evals_dir / f"blind_300__{key}.json"
        if not p300.exists():
            continue
        d300 = read(p300)
        assert_paired(g_r7, d300)
        assert_paired(g_r3, d300)
        c_r3 = compare(g_r3["outcomes"], d300["outcomes"])
        c_r7 = compare(g_r7["outcomes"], d300["outcomes"])
        lo, hi = wilson_ci(d300["wins"], d300["n"])

        def _ood(pkey: str) -> str:
            fp = evals_dir / f"{pkey}__{key}.json"
            if not fp.exists():
                return "—"
            dd = read(fp)
            return f"{dd['wins']}/{dd['n']} (**{dd['win_rate']*100:.1f}%**)"

        official_rows[key] = dict(
            label=label,
            steps=steps,
            blind_300=dict(wins=d300["wins"], n=d300["n"], win_rate=d300["win_rate"], ci95=[lo, hi]),
            vs_guided_r3=c_r3,
            vs_guided_r7=c_r7,
        )
        L.append(
            f"| {label} | {steps:,} | **{d300['wins']}/{d300['n']} ({d300['win_rate']*100:.1f}%)** [{lo*100:.1f}–{hi*100:.1f}%] | "
            f"{_ood('ood_spawn_150')} | {_ood('ood_roster_150')} | "
            f"**{c_r3['pp']:+.2f} pp** (`p={c_r3['p']:.3g}`) | **{c_r7['pp']:+.2f} pp** (`p={c_r7['p']:.3g}`) |"
        )

    # Append key BiCoSkill & ablation rows directly underneath for immediate paper Table 1 view
    sp_v53 = v53.get("extra_panels", {}).get("ood_spawn_150", {})
    ro_v53 = v53.get("extra_panels", {}).get("ood_roster_150", {})
    for key, label, steps in [
        ("llm_only_dsl", "LLM-Only DSL (Zero-Learning)", 0),
        ("llm_bc", "Shared LLM-Prior BC", 20_096),
        ("fixed_r3_latest", "Fixed Curriculum PPO (417K)", 417_224),
        ("guided_r3_route", "**BiCoSkill Full (417K Milestone)**", 417_224),
        ("fixed_r7_latest", "Fixed Curriculum PPO (1.01M)", 1_007_048),
        ("fixed_r7_route", "Fixed Curriculum + LLM Route (1.01M)", 1_007_048),
        ("heuristic_r7_route", "Heuristic Non-LLM CoEv + Shrink (1.01M)", 1_007_048),
        ("guided_r7_latest", "BiCoSkill Guided — Latest Only (1.01M)", 1_007_048),
        ("guided_r7_global_best", "BiCoSkill Guided — Global Best (1.01M)", 1_007_048),
        ("guided_r7_route", "**BiCoSkill Full Co-Evolved (1.01M)**", 1_007_048),
    ]:
        e = v53["blind_300"][key]
        lo, hi = e["ci95"]
        s_sp = f"{sp_v53[key]['wins']}/{sp_v53[key]['n']} (**{sp_v53[key]['win_rate']*100:.1f}%**)" if key in sp_v53 else "—"
        s_ro = f"{ro_v53[key]['wins']}/{ro_v53[key]['n']} (**{ro_v53[key]['win_rate']*100:.1f}%**)" if key in ro_v53 else "—"
        d_cur = _load_v53_blind(key)
        c3 = compare(g_r3["outcomes"], d_cur["outcomes"]) if key != "guided_r3_route" else None
        c7 = compare(g_r7["outcomes"], d_cur["outcomes"]) if key != "guided_r7_route" else None
        s3 = f"{c3['pp']:+.2f} pp (`p={c3['p']:.3g}`)" if c3 else "ref (417K)"
        s7 = f"{c7['pp']:+.2f} pp (`p={c7['p']:.3g}`)" if c7 else "**ref (1.01M)**"
        L.append(
            f"| {label} | {steps:,} | **{e['wins']}/{e['n']} ({e['win_rate']*100:.1f}%)** [{lo*100:.1f}–{hi*100:.1f}%] | "
            f"{s_sp} | {s_ro} | {s3} | {s7} |"
        )
    L.append("")

    save_json(b_dir / "master_comparison.json", dict(official=official_rows, v53_blind_300=v53["blind_300"]))
    (run_dir / "MASTER_REPORT.md").write_text("\n".join(L) + "\n", encoding="utf-8")
    print(f"[BASELINES] Updated {run_dir / 'MASTER_REPORT.md'}", flush=True)


def run_suite(
    stages: List[str],
    device: str = "0",
    workers: int = 8,
    seed: int = 101,
    run_dir: Path = DIR,
) -> None:
    p300 = run_dir / "panels/blind_300.json"
    psp = run_dir / "panels/ood_spawn_150.json"
    pro = run_dir / "panels/ood_roster_150.json"
    for p in (p300, psp, pro):
        if not p.exists():
            raise FileNotFoundError(f"V5.3 panel missing: {p} (run study_v53.py prepare first)")

    b_dir = run_dir / "official_baselines"
    evals_dir = b_dir / "evals"
    logs_dir = b_dir / "logs"
    evals_dir.mkdir(parents=True, exist_ok=True)
    logs_dir.mkdir(parents=True, exist_ok=True)

    # 1. Existing checkpoints
    if "existing" in stages:
        if EXISTING_MAPPO_401K.exists():
            for pkey, pp in (("blind_300", p300), ("ood_spawn_150", psp), ("ood_roster_150", pro)):
                eval_ckpt("mappo", EXISTING_MAPPO_401K, pp, evals_dir / f"{pkey}__official_mappo_401k.json", logs_dir / f"eval_{pkey}_mappo_401k.log", device)
        if EXISTING_QMIX_300K.exists():
            eval_ckpt("qmix", EXISTING_QMIX_300K, p300, evals_dir / "blind_300__official_qmix_300k.json", logs_dir / "eval_blind_300_qmix_300k.log", device)
        if EXISTING_DMAWM_55K.exists():
            eval_ckpt("dmawm", EXISTING_DMAWM_55K, p300, evals_dir / "blind_300__official_dmawm_55k.json", logs_dir / "eval_blind_300_dmawm_55k.log", device)
        render_master_report(run_dir)

    # 2. Official QMIX 1,005,000 steps (covers BOTH 400K and 1.0M!)
    if "qmix_1m" in stages:
        qdir = b_dir / f"train_qmix_1m_s{seed}"
        if not (qdir / "training_exit.json").exists():
            cmd = [
                str(VENV_PY), "-B", str(LAUNCH_BASE), "qmix",
                "--race", "protoss", "--study", "main",
                "--steps", "1005000", "--seed", str(seed),
                "--device", str(device), "--workers", str(workers),
                "--output", str(qdir),
            ]
            run_cmd(cmd, logs_dir / "train_qmix_1m.log", "train_qmix_1m")
        s400, c400 = find_pymarl_ckpt(qdir, "qmix", seed, target_step=400_000)
        s1m, c1m = find_pymarl_ckpt(qdir, "qmix", seed, target_step=None)
        print(f"[BASELINES] QMIX checkpoints selected: 400K={s400} ({c400}), 1M={s1m} ({c1m})", flush=True)
        eval_ckpt("qmix", c400, p300, evals_dir / "blind_300__official_qmix_400k.json", logs_dir / "eval_blind_300_qmix_400k.log", device)
        for pkey, pp in (("blind_300", p300), ("ood_spawn_150", psp), ("ood_roster_150", pro)):
            eval_ckpt("qmix", c1m, pp, evals_dir / f"{pkey}__official_qmix_1m.json", logs_dir / f"eval_{pkey}_qmix_1m.log", device)
        render_master_report(run_dir)

    # 3. Official MAPPO 1,005,000 steps
    if "mappo_1m" in stages:
        mdir = b_dir / f"train_mappo_1m_s{seed}"
        if not (mdir / "training_exit.json").exists():
            cmd = [
                str(VENV_PY), "-B", str(LAUNCH_BASE), "mappo",
                "--race", "protoss", "--study", "main",
                "--steps", "1005000", "--seed", str(seed),
                "--device", str(device), "--workers", str(workers),
                "--output", str(mdir),
            ]
            run_cmd(cmd, logs_dir / "train_mappo_1m.log", "train_mappo_1m")
        s1m, c1m = find_pymarl_ckpt(mdir, "mappo", seed, target_step=None)
        print(f"[BASELINES] MAPPO 1M checkpoint selected: {s1m} ({c1m})", flush=True)
        for pkey, pp in (("blind_300", p300), ("ood_spawn_150", psp), ("ood_roster_150", pro)):
            eval_ckpt("mappo", c1m, pp, evals_dir / f"{pkey}__official_mappo_1m.json", logs_dir / f"eval_{pkey}_mappo_1m.log", device)
        render_master_report(run_dir)

    # 4. Official DMAWM (ICML 2026) FULL 405,000 real env steps
    if "dmawm_405k" in stages:
        ddir = b_dir / f"train_dmawm_405k_s{seed}"
        if not (ddir / "training_exit.json").exists():
            cmd = [
                str(VENV_PY), "-B", str(LAUNCH_RECENT), "dmawm",
                "--race", "protoss", "--study", "main",
                "--steps", "405000", "--seed", str(seed),
                "--device", str(device), "--workers", str(workers),
                "--output", str(ddir),
            ]
            run_cmd(cmd, logs_dir / "train_dmawm_405k.log", "train_dmawm_405k")
        exit_rec = read(ddir / "training_exit.json")
        if exit_rec.get("status") != "training_loop_returned" or int(exit_rec.get("real_env_steps", 0)) < 400_000:
            raise RuntimeError(f"DMAWM did not cleanly reach 400K: {exit_rec}")
        ckpt_dir = Path(exit_rec["checkpoint_dir"])
        for pkey, pp in (("blind_300", p300), ("ood_spawn_150", psp), ("ood_roster_150", pro)):
            eval_ckpt("dmawm", ckpt_dir, pp, evals_dir / f"{pkey}__official_dmawm_405k.json", logs_dir / f"eval_{pkey}_dmawm_405k.log", device)
        render_master_report(run_dir)

    if "report" in stages:
        render_master_report(run_dir)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument(
        "stages",
        nargs="+",
        choices=["existing", "qmix_1m", "mappo_1m", "dmawm_405k", "report", "all"],
    )
    ap.add_argument("--device", default="0")
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--seed", type=int, default=101)
    args = ap.parse_args()
    st = ["existing", "qmix_1m", "mappo_1m", "dmawm_405k"] if "all" in args.stages else args.stages
    run_suite(st, device=args.device, workers=args.workers, seed=args.seed, run_dir=DIR)


if __name__ == "__main__":
    main()
