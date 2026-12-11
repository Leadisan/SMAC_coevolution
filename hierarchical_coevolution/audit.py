"""Read-only audit of frozen-rule coevolution pilot runs; no SC2 or model calls."""
from __future__ import annotations

import argparse
from collections import Counter
import hashlib
from itertools import combinations
import json
import math
from pathlib import Path
import sys


class AuditError(ValueError):
    pass


def require(condition, message):
    if not condition:
        raise AuditError(message)


def read(path):
    with Path(path).open(encoding="utf-8") as stream:
        return json.load(stream)


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def digest(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, ensure_ascii=True,
                                    separators=(",", ":")).encode()).hexdigest()


def wilson(successes, total, z=1.959963984540054):
    require(total > 0 and 0 <= successes <= total, "invalid binomial counts")
    p = successes / total
    scale = 1 + z * z / total
    center = (p + z * z / (2 * total)) / scale
    radius = z * math.sqrt(p * (1 - p) / total + z * z / (4 * total * total)) / scale
    return [max(0.0, center - radius), min(1.0, center + radius)]


def binomial_tail(n, p, start, end):
    if p == 0:
        return float(start <= 0 <= end)
    if p == 1:
        return float(start <= n <= end)
    return math.fsum(math.exp(math.lgamma(n + 1) - math.lgamma(i + 1)
                             - math.lgamma(n - i + 1) + i * math.log(p)
                             + (n - i) * math.log1p(-p)) for i in range(start, end + 1))


def exact_binomial_interval(k, n, alpha=0.05):
    """Clopper-Pearson interval computed by monotone binomial-tail inversion."""
    require(n > 0 and 0 <= k <= n, "invalid binomial counts")
    lower, upper = 0.0, 1.0
    if k:
        lo, hi = 0.0, 1.0
        for _ in range(70):
            mid = (lo + hi) / 2
            if binomial_tail(n, mid, k, n) < alpha / 2:
                lo = mid
            else:
                hi = mid
        lower = (lo + hi) / 2
    if k < n:
        lo, hi = 0.0, 1.0
        for _ in range(70):
            mid = (lo + hi) / 2
            if binomial_tail(n, mid, 0, k) > alpha / 2:
                lo = mid
            else:
                hi = mid
        upper = (lo + hi) / 2
    return [lower, upper]


def paired_difference_interval(gains, losses, n):
    """Conservative >=95% coverage by Bonferroni on two discordance rates.

    The two marginal 97.5% Clopper-Pearson intervals need no independence
    assumption between gains and losses. Scenes remain the sampling units.
    """
    g = exact_binomial_interval(gains, n, alpha=0.025)
    l = exact_binomial_interval(losses, n, alpha=0.025)
    return [max(-1.0, g[0] - l[1]), min(1.0, g[1] - l[0])]


def unique_events(events, kind, episode, offset=0):
    selected = [e for e in events if e.get("event") == kind and e.get("episode") == episode]
    result = {}
    for row in selected:
        step = row["step"] + offset
        require(step not in result, f"duplicate {kind} at episode={episode} step={step}")
        result[step] = row
    return result


def load_run(path):
    path = Path(path).resolve()
    data = {name: read(path / (name + ".json")) for name in ("run", "summary", "manifest", "episodes")}
    run, summary, manifest, episodes = (data[k] for k in ("run", "summary", "manifest", "episodes"))
    require(summary.get("status") == "complete" and summary.get("error") is None, "run incomplete or failed")
    require(manifest.get("version") == 1, "unsupported manifest version")
    require(digest({k: v for k, v in manifest.items() if k != "sha256"}) == manifest["sha256"], "manifest content hash mismatch")
    expected = len(manifest["episodes"])
    require(expected > 0, "empty manifest")
    require(summary["completed_episodes"] == summary["expected_episodes"] == len(episodes) == expected,
            "completed/expected episode count mismatch")
    require(run["manifest_sha256"] == summary["manifest_sha256"] == manifest["sha256"], "run manifest mismatch")
    require(run["env_args"] == manifest["env_args"], "environment mismatch")
    require(len({e["sha256"] for e in manifest["episodes"]}) == expected, "duplicate scenarios")
    require(len({e["sc2_seed"] for e in manifest["episodes"]}) == expected, "duplicate SC2 seeds")
    meta = run["coevolution"]
    for key in ("arm", "split", "protocol_sha256", "plan_sha256", "execution_source_hashes"):
        require(key in meta, "missing coevolution provenance: " + key)
    require(bool(meta["execution_source_hashes"]), "missing execution source hashes")
    event_path = path / "events.jsonl"
    with event_path.open(encoding="utf-8") as stream:
        events = [json.loads(line) for line in stream if line.strip()]
    require(not any(e.get("event") == "run_failed" for e in events), "run_failed event present")
    require(len(list((path / "replays").glob("*.SC2Replay"))) == expected, "replay count mismatch")
    traces, diagnostics = {}, []
    boundary_skills, all_skills = Counter(), Counter()
    total_boundaries = total_rejected = total_observation_errors = 0
    n_agents = run["env_args"]["capability_config"]["n_units"]
    step_mul = run["env_args"].get("step_mul", 8)
    for index, (scenario, row) in enumerate(zip(manifest["episodes"], episodes), 1):
        require(row["episode"] == index, "episode ordering mismatch")
        require(digest(scenario["episode_config"]) == scenario["sha256"], "scenario hash mismatch")
        require(row["scenario_sha256"] == scenario["sha256"], "episode scenario mismatch")
        require(row["outcome"] in ("win", "loss", "draw", "timeout"), "unknown outcome")
        require((row["outcome"] == "win") == bool(row["info"].get("battle_won")), "win flag mismatch")
        replay = path / "replays" / f"episode-{index:04d}.SC2Replay"
        require(replay.is_file() and replay.stat().st_size > 0, "missing or empty replay")
        starts = [e for e in events if e.get("event") == "episode_started" and e.get("episode") == index]
        completed = [e for e in events if e.get("event") == "episode_completed" and e.get("episode") == index]
        require(len(starts) == len(completed) == 1, "missing/duplicate episode boundary")
        require(starts[0]["scenario_sha256"] == row["scenario_sha256"], "start scenario mismatch")
        require(starts[0]["initial_state_sha256"] == row["initial_state_sha256"], "initial hash mismatch")
        for key in ("outcome", "steps", "reward", "initial_state_sha256", "scenario_sha256"):
            require(completed[0][key] == row[key], "completion record mismatch: " + key)
        observations = unique_events(events, "skill_observation", index)
        decisions = unique_events(events, "skill_step", index)
        steps = unique_events(events, "step", index, offset=-1)
        expected_steps = set(range(row["steps"]))
        require(expected_steps and observations.keys() == decisions.keys() == steps.keys() == expected_steps,
                "incomplete or unaligned step events")
        require(math.isclose(math.fsum(e["reward"] for e in steps.values()), row["reward"], rel_tol=1e-10, abs_tol=1e-8),
                "reward sum mismatch")
        episode_boundaries, episode_changes, rejected, obs_errors = 0, 0, 0, 0
        previous_choice = None
        for step in sorted(steps):
            event, payload = steps[step], observations[step]["payload"]
            actions = event["actions"]
            require(isinstance(actions, list) and len(actions) == n_agents, "invalid joint action length")
            require(event["terminated"] == (step == row["steps"] - 1), "termination mismatch")
            require(event["game_loop"] == payload["state"]["game_loop"], "observation/action clock mismatch")
            feedback = event["feedback"]
            require(feedback["response_mapping"] == "exact", "ambiguous command mapping")
            require(feedback["from_game_loop"] == event["game_loop"] and feedback["to_game_loop"] - feedback["from_game_loop"] == step_mul,
                    "simulation clock mismatch")
            if step:
                require(event["game_loop"] == steps[step - 1]["feedback"]["to_game_loop"], "noncontiguous clock")
            for actor, action in enumerate(actions):
                require(type(action) is int, "noninteger action")
                question = payload["questions"].get(f"u{actor}")
                require(str(action) in question["criteria"] if question else action == 0, "illegal action")
                actor_feedback = feedback["actors"].get(f"u{actor}")
                if actor_feedback:
                    require(str(actor_feedback["requested_action_id"]) == str(action), "feedback action mismatch")
                    rejected += int(actor_feedback.get("submission") == "rejected")
                    obs_errors += len(actor_feedback.get("observation_errors", []))
            obs_errors += len(feedback.get("unmatched_observation_errors", []))
            coevo = decisions[step].get("coevolution")
            if str(meta["arm"]).lower() != "plain":
                require(isinstance(coevo, dict), "missing coevolution step telemetry")
            if coevo is not None:
                for key in ("decision_boundary", "choice", "selected_skill", "posture", "features", "rule_index", "plan_sha256", "online_llm_calls"):
                    require(key in coevo, "missing decision field: " + key)
                require(type(coevo["decision_boundary"]) is bool, "decision_boundary must be boolean")
                require(coevo["plan_sha256"] == meta["plan_sha256"], "decision plan hash mismatch")
                require(coevo["online_llm_calls"] == 0, "unexpected online LLM call in compiled-plan experiment")
                skill = coevo["selected_skill"]
                require(isinstance(skill, str) and bool(skill), "invalid selected skill")
                require(decisions[step]["skill"] == skill, "selected skill disagrees with executed skill telemetry")
                choice = (skill, coevo["posture"])
                all_skills[skill] += 1
                if coevo["decision_boundary"]:
                    episode_boundaries += 1
                    boundary_skills[skill] += 1
                    episode_changes += int(previous_choice is not None and choice != previous_choice)
                    previous_choice = choice
        traces[index] = {"observations": observations, "steps": steps, "decisions": decisions}
        diagnostics.append({"episode": index, "scenario_sha256": row["scenario_sha256"],
                            "outcome": row["outcome"], "steps": row["steps"], "boundaries": episode_boundaries,
                            "selection_changes": episode_changes, "rejected_commands": rejected,
                            "observation_errors": obs_errors})
        total_boundaries += episode_boundaries
        total_rejected += rejected
        total_observation_errors += obs_errors
    outcomes = {name: sum(e["outcome"] == name for e in episodes) for name in ("win", "loss", "draw", "timeout")}
    require(summary["outcomes"] == outcomes, "summary outcome count mismatch")
    require(math.isclose(summary["win_rate"], outcomes["win"] / expected), "summary win rate mismatch")
    data.update(path=str(path), traces=traces, events=events,
                audit={"status": "complete", "path": str(path), "arm": meta["arm"], "split": meta["split"],
                       "protocol_sha256": meta["protocol_sha256"], "plan_sha256": meta["plan_sha256"],
                       "manifest_sha256": manifest["sha256"], "execution_source_hashes": meta["execution_source_hashes"],
                       "games": expected, "environment_steps": sum(e["steps"] for e in episodes),
                       "replays": expected, "outcomes": outcomes, "win_rate": outcomes["win"] / expected,
                       "win_rate_wilson_95": wilson(outcomes["win"], expected),
                       "decision_boundaries": total_boundaries, "boundary_skill_counts": dict(boundary_skills),
                       "step_skill_counts": dict(all_skills), "rejected_commands": total_rejected,
                       "observation_errors": total_observation_errors,
                       "command_acceptance_passed": total_rejected == 0,
                       "episodes": diagnostics,
                       "selection_log_semantics": "skill_started records the runner default request; actual selection is coevolution.selected_skill and skill_step.skill",
                       "artifact_sha256": {f: sha(path / f) for f in ("run.json", "summary.json", "manifest.json", "episodes.json", "events.jsonl")}})
    return data


def compare(base, other, *, identity=False):
    for key in ("manifest_sha256", "source_hashes", "versions", "env_args", "skill_parameters", "skill_source_hashes"):
        require(base["run"][key] == other["run"][key], "paired metadata mismatch: " + key)
    for key in ("protocol_sha256", "execution_source_hashes", "split"):
        require(base["run"]["coevolution"][key] == other["run"]["coevolution"][key], "paired provenance mismatch: " + key)
    pairs = []
    for b, o in zip(base["episodes"], other["episodes"]):
        ep = b["episode"]
        for key in ("episode", "scenario_sha256", "initial_state_sha256"):
            require(b[key] == o[key], "paired initial identity mismatch: " + key)
        bt, ot = base["traces"][ep], other["traces"][ep]
        common = sorted(bt["steps"].keys() & ot["steps"].keys())
        first_action_difference = next((s for s in common if bt["steps"][s]["actions"] != ot["steps"][s]["actions"]), None)
        matched_prefix = 0
        for step in common:
            if bt["observations"][step]["payload"] != ot["observations"][step]["payload"]:
                break
            if bt["steps"][step]["actions"] != ot["steps"][step]["actions"]:
                break
            if bt["steps"][step]["feedback"] != ot["steps"][step]["feedback"]:
                break
            matched_prefix += 1
        if identity:
            require(b["steps"] == o["steps"] and b["outcome"] == o["outcome"] and b["reward"] == o["reward"], "identity outcome mismatch")
            for step in common:
                for key in ("actions", "feedback", "reward", "terminated", "game_loop"):
                    require(bt["steps"][step][key] == ot["steps"][step][key], "identity step mismatch: " + key)
                require(bt["observations"][step]["payload"] == ot["observations"][step]["payload"], "identity observation mismatch")
        pairs.append({"episode": ep, "scenario_sha256": b["scenario_sha256"], "base": b["outcome"], "other": o["outcome"],
                      "delta_win": int(o["outcome"] == "win") - int(b["outcome"] == "win"),
                      "delta_reward": o["reward"] - b["reward"], "base_steps": b["steps"], "other_steps": o["steps"],
                      "first_action_difference": first_action_difference, "matched_observed_action_prefix_steps": matched_prefix})
    n = len(pairs)
    gains, losses = sum(p["delta_win"] > 0 for p in pairs), sum(p["delta_win"] < 0 for p in pairs)
    discordances = gains + losses
    exact_p = min(1.0, 2 * binomial_tail(discordances, 0.5, 0, min(gains, losses))) if discordances else 1.0
    return {"status": "complete", "base": base["path"], "other": other["path"], "identity_requested": identity,
            "identity_passed": True if identity else None, "n_pairs": n, "gained_wins": gains, "lost_wins": losses,
            "paired_win_difference": (gains - losses) / n,
            "paired_difference_conservative_exact_95": paired_difference_interval(gains, losses, n),
            "interval_method": "Bonferroni combination of two 97.5% Clopper-Pearson intervals for gain/loss rates",
            "exact_mcnemar_two_sided_p": exact_p,
            "games_with_action_difference": sum(p["first_action_difference"] is not None for p in pairs),
            "mean_reward_difference": math.fsum(p["delta_reward"] for p in pairs) / n, "pairs": pairs,
            "interpretation": "All complete scenario pairs retained; small bounded diagnostic, no equivalence or superiority claim."}


def audit_runs(paths, *, identity=False):
    require(len(paths) >= 1, "at least one run required")
    result = {"schema_version": 1, "kind": "frozen_rule_upper_feedback_pilot_audit", "status": "complete",
              "audit_source_sha256": sha(__file__), "runs": {}, "comparisons": {}, "errors": [],
              "claim_scope": "Execution integrity and paired outcomes; no neural lower-skill training or LLM weight-training evidence."}
    loaded = {}
    for label, path in paths.items():
        try:
            loaded[label] = load_run(path)
            result["runs"][label] = loaded[label]["audit"]
        except (AuditError, OSError, KeyError, TypeError, ValueError) as error:
            result["errors"].append({"run": label, "type": type(error).__name__, "message": str(error)})
    if not result["errors"]:
        for left, right in combinations(loaded, 2):
            try:
                result["comparisons"][left + "__vs__" + right] = compare(loaded[left], loaded[right], identity=identity)
            except (AuditError, KeyError, TypeError, ValueError) as error:
                result["errors"].append({"comparison": [left, right], "type": type(error).__name__, "message": str(error)})
    if result["errors"]:
        result["status"] = "failed"
    result["totals"] = {name: sum(v[name] for v in result["runs"].values()) for name in ("games", "environment_steps", "replays")}
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--runs", action="append", required=True, metavar="LABEL=PATH")
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--identity", action="store_true", help="Require all supplied runs to have identical executed traces")
    args = parser.parse_args()
    paths = {}
    for item in args.runs:
        label, sep, path = item.partition("=")
        if not sep or not label or not path or label in paths:
            parser.error("--runs must contain unique LABEL=PATH entries")
        paths[label] = path
    if args.output.exists():
        raise FileExistsError(args.output)
    result = audit_runs(paths, identity=args.identity)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("x", encoding="utf-8") as stream:
        json.dump(result, stream, ensure_ascii=False, indent=2, allow_nan=False)
        stream.write("\n")
    print(json.dumps({"status": result["status"], "output": str(args.output), "totals": result["totals"], "errors": result["errors"]}, ensure_ascii=False))
    return 0 if result["status"] == "complete" else 2


if __name__ == "__main__":
    sys.exit(main())
