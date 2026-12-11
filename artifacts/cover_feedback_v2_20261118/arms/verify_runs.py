"""Replay every recorded decision and validate native games, pairs and artifacts."""
import argparse
from collections import Counter
from itertools import combinations
import json
from pathlib import Path

from run import ARMS, FLAGS, HERE, HISTORY, PLAN, MechanismManager, check_sources, read, runner, sha, skill_runtime, validate_manifest, write
from bridge.config import digest


def load_arm(split, arm, protocol):
    directory = HERE / split / arm
    reused = split == "development" and arm == "P0_K0"
    run = read(directory / "run.json")
    summary = read(directory / "summary.json")
    manifest = read(directory / "manifest.json")
    episodes = read(directory / "episodes.json")
    validate_manifest(manifest)
    assert manifest["sha256"] == run["manifest_sha256"] == summary["manifest_sha256"] == protocol[split]["sha256"]
    assert (run["observation_protocol"], run["native_teacher_control"]) == ("smacv2-visible-rows-v2", "off")
    assert run["versions"] == protocol["versions"]
    expected_runs = len(manifest["episodes"])
    assert len(list((directory / "replays").glob("*.SC2Replay"))) == len(episodes) == expected_runs
    assert summary["status"] == "complete" and summary["error"] is None
    assert summary["expected_episodes"] == summary["completed_episodes"] == expected_runs
    assert summary["pair_mode"] == "off" and summary["jev_requests"] == 0
    if reused:
        assert run["coevolution"]["plan_sha256"] == protocol["P0_sha256"]
    else:
        assert run["cover_mechanism"] == {"arm": arm, "split": split,
              "protocol_sha256": sha(HERE / "protocol.json"), "source_files": protocol["source_files"]}
    args = runner.parser().parse_args(["run", *FLAGS, "--manifest", protocol[split]["file"],
                                       "--output-dir", str(directory)])
    manager = MechanismManager(arm=arm, plan=read(PLAN), plan_sha256=sha(PLAN),
                               **skill_runtime.manager_configuration(args)["manager_kwargs"])
    traces = {e["episode"]: {"states": [], "memory": [], "actions": [], "skills": []} for e in episodes}
    counts = Counter()
    starts, ends, hashes, obs, previous = {}, {}, {}, None, None
    historical = {(e["episode"], e["step"]): e["mechanism"]
                  for e in read(HERE / "historical_mechanisms.json")} if reused else {}
    with (directory / "events.jsonl").open() as stream:
        for line in stream:
            e = json.loads(line)
            kind, ep = e["event"], e.get("episode")
            assert kind != "run_failed"
            if kind == "episode_started":
                assert ep not in starts and obs is None
                manager.reset()
                starts[ep] = e
                assert e["game_version"].startswith("4.10.")
            elif kind == "skill_observation":
                assert obs is None
                obs = (ep, e["step"], e["payload"])
                assert len(traces[ep]["actions"]) == e["step"]
                if not manager.active:
                    manager.select("adaptive_focus_fire", posture="balanced")
                actions, telemetry = manager.step(e["payload"], 5)
            elif kind == "skill_step":
                assert (ep, e["step"]) == obs[:2] and previous is None
                previous = e["step"]
                if reused:
                    assert historical[(ep, e["step"])] == telemetry["mechanism"]
                for key, value in telemetry.items():
                    if reused and key == "mechanism":
                        continue
                    if reused and key == "coevolution":
                        assert {**value, "arm": "B"} == e[key]
                    else:
                        assert e[key] == value, (ep, e["step"], key)
                mech = telemetry["mechanism"]
                traces[ep]["states"].append(digest(obs[2]))
                traces[ep]["memory"].append(mech["base_memory_before_select_sha256"])
                traces[ep]["skills"].append(telemetry["coevolution"]["choice"])
                counts["gated_boundaries"] += int(mech["gate_blocked"])
                counts["role_edit_steps"] += bool(mech["reassigned_supporters"])
                counts["role_edits"] += len(mech["reassigned_supporters"])
            elif kind == "step":
                assert (ep, e["step"] - 1) == obs[:2] and previous == e["step"] - 1
                assert e["actions"] == actions
                assert e["terminated"] == (e["step"] == episodes[ep - 1]["steps"])
                counts["joint_actions"] += 1
                counts["legal_individual_action_ids"] += len(actions)
                for actor in e["feedback"]["actors"].values():
                    counts["rejected_commands"] += actor["submission"] == "rejected"
                    counts["observed_order_errors"] += len(actor.get("observation_errors", []))
                counts["observed_order_errors"] += len(e["feedback"].get("unmatched_observation_errors", []))
                traces[ep]["actions"].append(tuple(actions))
                obs = previous = None
            elif kind == "episode_completed":
                assert ep not in ends and obs is None
                ends[ep] = e
    for index, (row, scenario) in enumerate(zip(episodes, manifest["episodes"]), 1):
        assert row["episode"] == index and ends[index]["outcome"] == row["outcome"]
        assert row["scenario_sha256"] == scenario["sha256"] == starts[index]["scenario_sha256"] == ends[index]["scenario_sha256"]
        assert starts[index]["initial_state_sha256"] == row["initial_state_sha256"] == ends[index]["initial_state_sha256"]
        assert len(traces[index]["actions"]) == row["steps"]
        assert (row["outcome"] == "win") == bool(row["info"].get("battle_won"))
        replay = directory / "replays" / f"episode-{index:04}.SC2Replay"
        assert replay.resolve() == Path(row["replay"]).resolve() and replay.stat().st_size > 0
    assert set(starts) == set(ends) == set(traces)
    assert counts["rejected_commands"] == 0
    assert counts["joint_actions"] == sum(e["steps"] for e in episodes)
    for f in sorted(directory.rglob("*")):
        if f.is_file():
            hashes[str(f.relative_to(directory))] = sha(f)
    return {"outcomes": [e["outcome"] for e in episodes], "games": len(episodes),
            "replays": expected_runs, "reused_historical": reused, "counts": dict(counts),
            "artifact_sha256": hashes}, traces, starts


def pair(left, right):
    _, ref, starts = left
    _, alt, starts_b = right
    cases = []
    for ep in ref:
        for key in ("initial_state_sha256", "scenario_sha256", "game_version"):
            assert starts[ep][key] == starts_b[ep][key]
        a, b = ref[ep], alt[ep]
        common = range(min(len(a["actions"]), len(b["actions"])))
        first_action = next((s for s in common if a["actions"][s] != b["actions"][s]), None)
        first_selector = next((s for s in common if a["skills"][s] != b["skills"][s]), None)
        first_observation = next((s for s in common if a["states"][s] != b["states"][s]), None)
        first_memory = next((s for s in common if a["memory"][s] != b["memory"][s]), None)
        result = {"episode": ep, "first_action_difference": first_action,
                  "first_selected_choice_difference": first_selector,
                  "first_observation_difference": first_observation,
                  "first_base_memory_difference": first_memory}
        if first_action is None:
            assert first_observation is None and len(a["actions"]) == len(b["actions"])
        else:
            assert first_observation is None or first_observation > first_action
            result.update(before_first_action_memory_equal=a["memory"][first_action] == b["memory"][first_action],
                          before_first_action_observation_equal=a["states"][first_action] == b["states"][first_action])
        cases.append(result)
    return cases


def verify(split):
    protocol = read(HERE / "protocol.json")
    check_sources(HISTORY)
    assert sha(HISTORY / "protocol.json") == protocol["upstream_protocol_sha256"]
    assert all(sha(HERE / file) == value for file, value in protocol["source_files"].items())
    runs = {arm: load_arm(split, arm, protocol) for arm in ARMS}
    comparisons = {f"{a}__{b}": pair(runs[a], runs[b]) for a, b in combinations(ARMS, 2)}
    write(HERE / f"verified_{split}.json", {"status": "complete", "protocol_sha256": sha(HERE / "protocol.json"),
          "audit_source_sha256": sha(Path(__file__)), "runs": {k: v[0] for k, v in runs.items()},
          "paired_prefix_audits": comparisons})


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("split", choices=("development", "fresh"))
    verify(parser.parse_args().split)
