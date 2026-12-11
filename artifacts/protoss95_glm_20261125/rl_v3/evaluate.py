"""Small paired native evaluation of frozen G and a greedy full-team checkpoint."""
import argparse
import json
from pathlib import Path
import signal
import sys

import numpy as np

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from rl_v3.baseline import ROOT, sha256, verify_g
from rl_v3.numpy_inference import NumpyPolicy
from rl_v3.rollout import PairOption, native_runtime, run_episode
from rl_v3.paths import output_path


PUBLIC_FRAME = ("allies", "enemies", "summary", "global", "alive", "enemy_mask", "legal",
                "reset", "prev_base_action", "prev_exec_action", "outcomes")


def common_prefix_actions(baseline_path, policy_path):
    """Count only decisions reached by identical commands and identical encoded public histories.

    The first different joint command is included. Subsequent frames follow different state
    trajectories. Identical early actions followed by a different observation are reported.
    """
    result = dict(matched_decisions=0, live_unit_decisions=0, differing_unit_actions=0,
                  first_difference_step=None, differing_allies=[], end_reason="both_complete")
    with np.load(baseline_path, allow_pickle=False) as a, np.load(policy_path, allow_pickle=False) as b:
        # Materialize the compressed columns once. Repeated array indexing on NpzFile
        # would decompress the entire episode at every decision.
        left = {k: a[k] for k in (*PUBLIC_FRAME, "actions", "base_action")}
        right = {k: b[k] for k in (*PUBLIC_FRAME, "actions", "base_action")}
    count = min(len(left["actions"]), len(right["actions"]))
    for t in range(count):
        if not all(np.array_equal(left[key][t], right[key][t]) for key in PUBLIC_FRAME):
            result.update(end_reason="public_history_mismatch", mismatch_step=t + 1)
            return result
        if not np.array_equal(left["base_action"][t], right["base_action"][t]):
            result.update(end_reason="g_suggestion_mismatch", mismatch_step=t + 1)
            return result
        changed = np.flatnonzero(left["alive"][t] & (left["actions"][t] != right["actions"][t]))
        result["matched_decisions"] += 1
        result["live_unit_decisions"] += int(left["alive"][t].sum())
        if changed.size:
            result.update(end_reason="first_action_difference", first_difference_step=t + 1,
                          differing_unit_actions=len(changed), differing_allies=changed.tolist())
            return result
    if len(left["actions"]) != len(right["actions"]):
        result["end_reason"] = "different_episode_lengths"
    return result


def _save_report(output, report):
    temporary = output / "report.tmp"
    temporary.write_text(json.dumps(report, indent=2, ensure_ascii=False) + "\n")
    temporary.replace(output / "report.json")


def evaluate(weights, output, episodes=4, seed=327800000, mode='full_team', hybrid_cfg=None):
    if episodes < 1:
        raise ValueError("episodes must be positive")
    if mode not in ('full_team', 'combat_after_muster', 'hybrid'):
        raise ValueError('evaluation mode must be full_team or combat_after_muster')
    output = output_path(output)
    proof = verify_g()
    weights = Path(weights).resolve()
    digest = sha256(weights)
    policy = NumpyPolicy.load(weights)
    if sha256(weights) != digest:
        raise ValueError("checkpoint changed while loading")
    # Old checkpoints consumed the previous G order. File metadata describes the actor.
    assisted = bool(policy.metadata["config"].get("use_base_history", True))
    output.mkdir(parents=True, exist_ok=False)
    _, _, _, generate, validate = native_runtime(output)
    params = ROOT / "artifacts/dual_track_20261122/protoss/manifests/learn.json"
    env_args = json.loads(params.read_text())["env_args"]
    manifest = generate(env_args, episodes, seed)
    validate(manifest)
    manifest_path = output / "manifest.json"
    manifest_path.write_text(json.dumps(manifest, indent=2) + "\n")
    report = dict(status="running", requested_pairs=episodes, completed_pairs=0, completed_games=0,
                  manifest_seed=seed, manifest_sha256=sha256(manifest_path), frozen_g=proof,
                  model_sha256=digest, mode=mode,
                  hybrid_config=hybrid_cfg,
                  actor_mode=(mode if mode in ('combat_after_muster', 'hybrid') else
                              'baseline_assisted' if assisted else 'pure_full_team'),
                  baseline_wins=0, candidate_wins=0, rescued=0, lost=0, net_wins=0,
                  baseline_win_rate=None, candidate_win_rate=None, paired_win_rate_delta=None,
                  prefix_live_unit_decisions=0, prefix_differing_unit_actions=0, pairs=[])
    _save_report(output, report)
    try:
        for j, scene in enumerate(manifest["episodes"]):
            pair_root = output / f"pair{j+1:04d}"
            current = dict(index=j + 1, scenario_sha256=scene["sha256"], sc2_seed=scene["sc2_seed"])
            report["pairs"].append(current)
            for arm in ("g", "candidate"):
                baseline = arm == "g"
                game = run_episode(scene, manifest["env_args"], pair_root / arm,
                                   policy=None if baseline else policy,
                                   model_sha256="" if baseline else digest,
                                   mode="pair_option" if baseline else mode,
                                   option=PairOption(enabled=False), greedy=True, group_id=j, purpose='evaluation', hybrid_cfg=hybrid_cfg)
                episode = game["episode"]
                if not episode["complete"]:
                    raise ValueError(f"incomplete native {arm} game in pair {j+1}")
                current[arm] = dict(initial_state_sha256=game["metadata"]["initial_state_sha256"],
                                    outcome=episode["outcome"], steps=episode["steps"],
                                    combat_start_step=game['metadata'].get('combat_start_step'))
                report["completed_games"] += 1
                _save_report(output, report)
            current["same_initial_state"] = current["g"]["initial_state_sha256"] == current["candidate"]["initial_state_sha256"]
            if not current["same_initial_state"]:
                raise ValueError(f"unmatched initial state for pair {j+1}")
            prefix = common_prefix_actions(pair_root / "g/episode.npz", pair_root / "candidate/episode.npz")
            current["common_prefix"] = prefix
            old_win = current["g"]["outcome"] == "win"
            new_win = current["candidate"]["outcome"] == "win"
            report["completed_pairs"] += 1
            report["baseline_wins"] += int(old_win)
            report["candidate_wins"] += int(new_win)
            report["rescued"] += int(new_win and not old_win)
            report["lost"] += int(old_win and not new_win)
            report["net_wins"] = report["rescued"] - report["lost"]
            n = report["completed_pairs"]
            report["baseline_win_rate"] = report["baseline_wins"] / n
            report["candidate_win_rate"] = report["candidate_wins"] / n
            report["paired_win_rate_delta"] = report["net_wins"] / n
            report["prefix_live_unit_decisions"] += prefix["live_unit_decisions"]
            report["prefix_differing_unit_actions"] += prefix["differing_unit_actions"]
            _save_report(output, report)
            print(f"pair {j+1}/{episodes}: G {current['g']['outcome']}, candidate {current['candidate']['outcome']}", flush=True)
    except BaseException as exc:
        report.update(status="interrupted" if isinstance(exc, KeyboardInterrupt) else "failed",
                      error=f"{type(exc).__name__}: {exc}")
        _save_report(output, report)
        raise
    report["status"] = "complete"
    _save_report(output, report)
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--weights", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--episodes", type=int, default=4)
    parser.add_argument("--seed", type=int, default=327800000)
    parser.add_argument('--hybrid-cfg')
    parser.add_argument('--mode', choices=('full_team','combat_after_muster','hybrid'), default='full_team')
    args = parser.parse_args()

    def stop(signum, frame):
        raise KeyboardInterrupt(f"termination signal {signum}")

    signal.signal(signal.SIGTERM, stop)
    report = evaluate(args.weights, args.output, args.episodes, args.seed, args.mode, args.hybrid_cfg)
    print(json.dumps({k: v for k, v in report.items() if k != "pairs"}, ensure_ascii=False))


if __name__ == "__main__":
    main()
