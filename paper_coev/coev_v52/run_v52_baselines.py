"""Run and strictly pair official MARL baselines (MAPPO 401K, QMIX 405K, DMAWM) on V5.2's sealed blind_test_300 panel."""

from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence

from paper_coev.coev_v51.stage1_compatibility import save_json, wilson_ci
from paper_coev.config import ROOT
from paper_coev.protocol import paired_stats

PYTHON = str(ROOT / "baselines" / ".venv-marl" / "bin" / "python")
EVAL_SCRIPT = str(ROOT / "baselines" / "eval_official_on_panel.py")
LAUNCH_SCRIPT = str(ROOT / "baselines" / "launch_baseline.py")

MAPPO_401K_CKPT = ROOT / "baselines" / "runs" / "l15_protoss_v2_s101" / "mappo_s101_405k" / "models" / "mappo_101" / "401499"
QMIX_300K_CKPT = ROOT / "baselines" / "runs" / "l14_protoss_400k_s101" / "qmix_s101" / "models" / "qmix_101" / "300558"
DMAWM_55K_CKPT = ROOT / "paper_coev" / "runs" / "bicoskill_v3_main_s101" / "external_baselines" / "dmawm_s101" / "ckpt"


def _clean_env() -> Dict[str, str]:
    env = os.environ.copy()
    env.update(
        PYTHONDONTWRITEBYTECODE="1",
        WANDB_MODE="disabled",
        OMP_NUM_THREADS="1",
        MKL_NUM_THREADS="1",
        OPENBLAS_NUM_THREADS="1",
    )
    for k in ("http_proxy", "https_proxy", "HTTP_PROXY", "HTTPS_PROXY", "all_proxy", "ALL_PROXY"):
        env.pop(k, None)
    return env


def _run(cmd: List[str], log_path: Path) -> None:
    log_path.parent.mkdir(parents=True, exist_ok=True)
    print(f"[V5.2 Baselines] RUN: {' '.join(cmd)}", flush=True)
    with log_path.open("w") as f:
        proc = subprocess.run(cmd, cwd=str(ROOT), env=_clean_env(), stdout=f, stderr=subprocess.STDOUT)
    if proc.returncode != 0:
        raise RuntimeError(f"Command failed (rc={proc.returncode}), see {log_path}")


def _latest_model_step_dir(models_root: Path) -> Path:
    cands = []
    for p in models_root.rglob("agent.th"):
        step_dir = p.parent
        if step_dir.name.isdigit():
            cands.append((int(step_dir.name), step_dir))
    if not cands:
        raise FileNotFoundError(f"No numeric checkpoint step dirs under {models_root}")
    cands.sort()
    return cands[-1][1]


def main(argv: Optional[Sequence[str]] = None) -> int:
    ap = argparse.ArgumentParser(description="Evaluate official MARL baselines on V5.2 sealed blind_test_300")
    ap.add_argument("--v52-run", default="bicoskill_v52_main_s1400")
    ap.add_argument("--device", default="0")
    ap.add_argument("--train-qmix-405k", action="store_true", help="Train fresh official QMIX 405K before eval")
    args = ap.parse_args(argv)

    v52_dir = ROOT / "paper_coev" / "runs" / args.v52_run
    panel_p = v52_dir / "panels" / "v52_blind_test_300.json"
    if not panel_p.exists():
        raise FileNotFoundError(f"Missing sealed V5.2 blind panel: {panel_p}")

    out_dir = v52_dir / "official_baselines"
    out_dir.mkdir(parents=True, exist_ok=True)
    eval_dev = f"cuda:{args.device}" if args.device != "cpu" else "cpu"

    results: Dict[str, Dict[str, Any]] = {}

    # 1. Official MAPPO 401,499 (already trained in L-15!)
    mappo_json = out_dir / "blind300__official_mappo_401k.json"
    if not mappo_json.exists():
        _run(
            [PYTHON, "-B", EVAL_SCRIPT, "--algorithm", "mappo", "--checkpoint", str(MAPPO_401K_CKPT),
             "--panel", str(panel_p), "--output", str(mappo_json), "--device", eval_dev],
            out_dir / "eval_mappo_401k.log",
        )
    results["official_mappo_401k"] = json.loads(mappo_json.read_text())
    print(f"[V5.2 Baselines] MAPPO 401K: {results['official_mappo_401k']['wins']}/300 ({results['official_mappo_401k']['win_rate']*100:.1f}%)", flush=True)

    # 2. Official QMIX (either fresh 405K training + eval, or L-14 300K fallback)
    if args.train_qmix_405k:
        time.sleep(5)
        qmix_train_dir = out_dir / "qmix_s101_405k"
        if not (qmix_train_dir / "training_exit.json").exists():
            if qmix_train_dir.exists():
                import shutil
                shutil.rmtree(qmix_train_dir)
            _run(
                [PYTHON, "-B", LAUNCH_SCRIPT, "qmix", "--race", "protoss", "--study", "main",
                 "--steps", "405000", "--seed", "101", "--device", args.device, "--workers", "8",
                 "--output", str(qmix_train_dir)],
                out_dir / "train_qmix_405k.log",
            )
        qmix_ckpt = _latest_model_step_dir(qmix_train_dir / "models")
        qmix_label = f"official_qmix_{qmix_ckpt.name}"
    else:
        qmix_ckpt = QMIX_300K_CKPT
        qmix_label = "official_qmix_300k"

    qmix_json = out_dir / f"blind300__{qmix_label}.json"
    if not qmix_json.exists():
        _run(
            [PYTHON, "-B", EVAL_SCRIPT, "--algorithm", "qmix", "--checkpoint", str(qmix_ckpt),
             "--panel", str(panel_p), "--output", str(qmix_json), "--device", eval_dev],
            out_dir / f"eval_{qmix_label}.log",
        )
    results[qmix_label] = json.loads(qmix_json.read_text())
    print(f"[V5.2 Baselines] {qmix_label}: {results[qmix_label]['wins']}/300 ({results[qmix_label]['win_rate']*100:.1f}%)", flush=True)

    # 3. Official DMAWM existing 55K checkpoint (honestly labeled as 55K!)
    if DMAWM_55K_CKPT.exists():
        # elements.Checkpoint needs the directory containing 'latest'.
        # Its parent contains the matching training configuration.
        latest = (DMAWM_55K_CKPT / "latest").read_text().strip()
        if (not latest.endswith("-000000055002") or Path(latest).name != latest
                or not (DMAWM_55K_CKPT / latest / "done").is_file()
                or not (DMAWM_55K_CKPT.parent / "config.yaml").is_file()):
            raise ValueError("Expected a complete DMAWM step 55002 checkpoint and its training configuration")
        dmawm_json = out_dir / "blind300__official_dmawm_55k.json"
        if not dmawm_json.exists():
            _run(
                [PYTHON, "-B", EVAL_SCRIPT, "--algorithm", "dmawm", "--checkpoint", str(DMAWM_55K_CKPT),
                 "--panel", str(panel_p), "--output", str(dmawm_json), "--device", eval_dev],
                out_dir / "eval_dmawm_55k.log",
            )
        results["official_dmawm_55k"] = json.loads(dmawm_json.read_text())
        print(f"[V5.2 Baselines] DMAWM 55K: {results['official_dmawm_55k']['wins']}/300 ({results['official_dmawm_55k']['win_rate']*100:.1f}%)", flush=True)

    # 4. Pair strictly against V5.2 F11 and write combined leaderboard!
    f11_p = v52_dir / "blind_evals" / "blind300__F11.json"
    f11_res = json.loads(f11_p.read_text())
    rows = []
    for k, r in results.items():
        # paired_stats counts successes of its second argument over the first.
        # Keep the unrounded exact tail probability even for very large effects.
        ps = paired_stats(r, f11_res)
        lo, hi = wilson_ci(r["wins"], len(r["episodes"]))
        rows.append(
            dict(
                method=k,
                wins=r["wins"],
                n=len(r["episodes"]),
                win_rate=round(r["win_rate"], 4),
                ci95=[round(lo, 4), round(hi, 4)],
                f11_delta_pp=round(100.0 * ps["net"] / ps["n"], 2),
                f11_saved=ps["saved"],
                f11_lost=ps["lost"],
                mcnemar_p=ps["p_value"],
            )
        )
    save_json(out_dir / "official_baselines_paired.json", dict(f11_wins=f11_res["wins"], rows=rows))
    md = ["# V5.2 同封存面板官方 MARL 基线配对结果（`v52_blind_test_300`）\n"]
    md.append("| 官方基线 | 胜局 (300) | 胜率 (95% CI) | BiCoSkill `F11` 净优势 | 精确 McNemar $p$ |")
    md.append("|---|---:|---|---|---:|")
    for row in rows:
        md.append(
            f"| `{row['method']}` | **{row['wins']}/{row['n']}** | **{row['win_rate']*100:.1f}%** "
            f"({row['ci95'][0]*100:.1f}–{row['ci95'][1]*100:.1f}%) | "
            f"**{row['f11_delta_pp']:+.2f} pp** (`+{row['f11_saved']}/−{row['f11_lost']}`) | {row['mcnemar_p']:.4g} |"
        )
    (out_dir / "OFFICIAL_BASELINES_REPORT.md").write_text("\n".join(md) + "\n")
    print(f"[V5.2 Baselines COMPLETE] Report at {out_dir / 'OFFICIAL_BASELINES_REPORT.md'}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
