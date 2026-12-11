"""Verify and evaluate an external LLM (Gemini / GPT) planner JSON against a frozen BiCoSkill run."""
from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any, Dict

import torch

from .config import configure_runtime

configure_runtime()

from .networks import HierarchicalSkillRunner, RecurrentCTDEActorCritic
from .upper_planner import verify_planner_response
from .vec_env import SubprocSMACVecEnv, exact_mcnemar, load_frozen_panel


def evaluate_external_planner(
    run_dir: Path,
    card_path: Path,
    planner_json_path: Path,
    tag: str,
    n_envs: int = 8,
) -> Dict[str, Any]:
    run_dir = Path(run_dir)
    summary = json.loads((run_dir / "summary.json").read_text(encoding="utf-8"))
    card = json.loads(Path(card_path).read_text(encoding="utf-8"))
    planner_spec = json.loads(Path(planner_json_path).read_text(encoding="utf-8"))

    valid_skills = sorted(summary["skills_dev"].keys())
    ver = verify_planner_response(planner_spec, card, valid_skills, require_empirical_evidence=True)
    print(f"[{tag}] Schema & JSON-pointer verification: {ver}", flush=True)
    if not ver["ok"]:
        return dict(tag=tag, verification=ver, evals={})

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    skills = {}
    for sid, rec in summary["skills_dev"].items():
        m, _ = RecurrentCTDEActorCritic.load(Path(rec["ckpt_path"]), device)
        skills[sid] = m

    race = summary["race"]
    vec = SubprocSMACVecEnv(n_envs=n_envs, race=race, regime="in_dist", n_units=5, base_seed=77700)
    out: Dict[str, Any] = dict(tag=tag, verification=ver, evals={})
    try:
        for pk in ("dev_panel", "test_in_dist", "test_ood_spawn", "test_ood_roster"):
            panel = load_frozen_panel(run_dir / "panels" / f"{pk}.json")
            hr = HierarchicalSkillRunner(skills, planner_spec, race, n_envs, device)
            res = vec.evaluate_panel(panel, hr, deterministic=True)
            base_out = summary["evals"][pk]["mappo_400k"]["outcomes"]
            mc = exact_mcnemar(base_out, res["outcomes"])
            out["evals"][pk] = dict(
                wins=res["wins"],
                n=res["n"],
                win_rate=res["win_rate"],
                ci95=res["ci95"],
                mean_return=res["mean_return"],
                vs_mappo_400k=mc,
                outcomes=res["outcomes"],
            )
            print(
                f"[{tag}/{pk}] {res['wins']}/{res['n']} ({res['win_rate']*100:.1f}%) "
                f"vs MAPPO: net={mc['net']:+d} p={mc['p_value']:.4f}",
                flush=True,
            )
    finally:
        vec.close()

    out_path = run_dir / "evals" / f"external_planner__{tag}.json"
    out_path.write_text(json.dumps(out, indent=2), encoding="utf-8")
    return out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--run-dir", required=True)
    ap.add_argument("--card", required=True)
    ap.add_argument("--planner", required=True)
    ap.add_argument("--tag", required=True)
    ap.add_argument("--n-envs", type=int, default=8)
    args = ap.parse_args()
    evaluate_external_planner(Path(args.run_dir), Path(args.card), Path(args.planner), args.tag, args.n_envs)


if __name__ == "__main__":
    main()
