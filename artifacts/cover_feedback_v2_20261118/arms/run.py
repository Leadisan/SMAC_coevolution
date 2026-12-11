"""Prepare protocol, verify and reuse historical B, run native serial games."""
import argparse
import asyncio
import json
import subprocess
import sys
from datetime import datetime, timezone
from pathlib import Path

from mechanism import ARMS, HERE, ROOT, MechanismManager
from hierarchical_coevolution.study import (
    FLAGS, check_sources, generate_manifest, read, require_audit, runner, sha, skill_runtime,
    validate_manifest, write,
)

HISTORY = ROOT / "artifacts/coevolution_start_v2_20261116"
PLAN = HISTORY / "plans/initial.json"
FRESH_SEED = 18112600


def replay_original():
    args = runner.parser().parse_args(["run", *FLAGS, "--manifest", str(HISTORY / "development.json"),
                                      "--output-dir", str(HERE)])
    kwargs = skill_runtime.manager_configuration(args)["manager_kwargs"]
    manager = MechanismManager(arm="P0_K0", plan=read(PLAN), plan_sha256=sha(PLAN), **kwargs)
    steps = 0
    sidecar = []
    with (HISTORY / "development/B/events.jsonl").open() as stream:
        for line in stream:
            event = json.loads(line)
            if event["event"] == "episode_started":
                manager.reset()
            elif event["event"] == "skill_observation":
                if not manager.active:
                    manager.select("adaptive_focus_fire", posture="balanced")
                actions, telemetry = manager.step(event["payload"], 5)
                sidecar.append({"episode": event["episode"], "step": event["step"],
                                "mechanism": telemetry["mechanism"]})
            elif event["event"] == "skill_step":
                historical = {k: v for k, v in event.items() if k not in (
                    "event", "skill_version", "episode", "step", "game_loop", "coevolution")}
                assert historical == {k: v for k, v in telemetry.items() if
                                      k not in ("coevolution", "mechanism")}
                for key, value in event["coevolution"].items():
                    if key != "arm":
                        assert telemetry["coevolution"][key] == value, key
            elif event["event"] == "step":
                assert event["actions"] == actions
                steps += 1
    assert steps == len(sidecar)
    return steps, sidecar


def prepare():
    historical = check_sources(HISTORY)
    require_audit(HISTORY, "development_audit.json", {"A": "development/A", "B": "development/B"})
    frozen = read(PLAN.with_name("initial_freeze.json"))
    assert frozen["sha256"] == sha(PLAN) and frozen["protocol_sha256"] == sha(HISTORY / "protocol.json")
    development = read(HISTORY / "development.json")
    validate_manifest(development)
    fresh = generate_manifest(development["env_args"], 12, FRESH_SEED)
    new_hashes = {row["sha256"] for row in fresh["episodes"]}
    new_seeds = {row["sc2_seed"] for row in fresh["episodes"]}
    checked = {}
    names = ("smoke", "development", "holdout", "fresh", "replication", "confirmation",
             "acceptance", "screen", "regression", "manifest")
    for path in (ROOT / "artifacts").rglob("*.json"):
        if HERE.parent in path.parents or not any(name in path.stem for name in names):
            continue
        data = read(path)
        if not isinstance(data, dict) or not isinstance(data.get("episodes"), list) or "env_args" not in data:
            continue
        validate_manifest(data)
        assert new_hashes.isdisjoint(e["sha256"] for e in data["episodes"])
        assert new_seeds.isdisjoint(e["sc2_seed"] for e in data["episodes"])
        checked[str(path.relative_to(ROOT))] = sha(path)
    assert len(new_hashes) == len(new_seeds) == 12 and len(checked) > 100
    steps, sidecar = replay_original()
    output = HERE / "development"
    output.mkdir(exist_ok=True)
    (output / "P0_K0").symlink_to(HISTORY / "development/B", target_is_directory=True)
    write(HERE / "historical_manifests.json", checked)
    write(HERE / "fresh_manifest.json", fresh)
    write(HERE / "historical_mechanisms.json", sidecar)
    reference = read(HISTORY / "development/B/run.json")
    write(HERE / "protocol.json", {
        "frozen_utc": datetime.now(timezone.utc).isoformat(), "arms": ARMS,
        "library_and_gate_authorship": "researcher-specified diagnostic rules, no training",
        "P0": "unchanged historical B", "P0_sha256": sha(PLAN),
        "Pgate": "At a B boundary selecting cover, run the unchanged entry cover allocator on the current visible payload. The lowest living health+shield fraction (tie ID) must be assigned and have a scored legal movement whose composite standing-minus-movement score is positive or whose predicted visible threat count decreases. Otherwise run adaptive_balanced for its usual window.",
        "K1": "At each executed cover step, when the lowest-ratio living ally holds a retreat role, has no accepted retreat movement, and at least one secondary retreat role exists, keep only the primary in retreat. Recompute native cover roles, firing budget, fallbacks and commits. Raw risk detections are retained.",
        "flags": FLAGS, "versions": reference["versions"], "environment": development["env_args"],
        "development": {"file": str(HISTORY / "development.json"), "sha256": development["sha256"],
                        "reuse_P0_K0": str(HISTORY / "development/B"), "offline_exact_joint_actions": steps,
                        "offline_native_telemetry_exact_except_arm": True},
        "fresh": {"file": str(HERE / "fresh_manifest.json"), "sha256": fresh["sha256"],
                  "count": 12, "first_seed": FRESH_SEED, "last_seed": FRESH_SEED + 11,
                  "disjoint_historical_manifests": len(checked)},
        "analysis": "all episodes paired by scenario, SC2 seed, initial digest; primary full-battle wins, gains/losses per arm, interaction; no-opportunities and action-identical episodes retained",
        "source_files": {name: sha(HERE / name) for name in ("mechanism.py", "run.py")},
        "upstream_protocol_sha256": sha(HISTORY / "protocol.json"),
        "execution_source_hashes": historical["execution_source_hashes"],
        "observations": "team union of visible SMACv2 rows and own legal action menus; preview is a pure same-payload allocation, no future simulation",
    })


def run(split, arm):
    protocol = read(HERE / "protocol.json")
    check_sources(HISTORY)
    for name, expected in protocol["source_files"].items():
        assert sha(HERE / name) == expected
    assert sha(PLAN) == protocol["P0_sha256"] and FLAGS == protocol["flags"]
    manifest_path = Path(protocol[split]["file"])
    manifest = read(manifest_path)
    validate_manifest(manifest)
    assert protocol[split]["sha256"] == manifest["sha256"]
    output = HERE / split / arm
    args = runner.parser().parse_args(["run", *FLAGS, "--manifest", str(manifest_path),
                                       "--output-dir", str(output), "--sc2-path", str(ROOT / "StarCraftII")])
    original = runner.write_json
    def provenance(path, value):
        if Path(path).name == "run.json":
            reference = read(HISTORY / "development/B/run.json")
            for key in ("versions", "native_teacher_control", "method", "skill_parameters", "source_hashes",
                        "skill_source_hashes", "env_args", "observation_protocol"):
                assert value[key] == reference[key], key
            value = {**value, "cover_mechanism": {"arm": arm, "split": split,
                      "protocol_sha256": sha(HERE / "protocol.json"), "source_files": protocol["source_files"]}}
        original(path, value)
    runner.write_json = provenance
    skill_runtime.load_manager = lambda version="current": lambda **kw: MechanismManager(
        arm=arm, plan=read(PLAN), plan_sha256=sha(PLAN), **kw)
    result = asyncio.run(runner.evaluate(args, manifest, "adaptive-skill", output))
    if result["status"] != "complete":
        raise RuntimeError(result.get("error"))
    assert result["completed_episodes"] == len(manifest["episodes"])


def batch():
    for split in ("development", "fresh"):
        for arm in ARMS:
            if split == "development" and arm == "P0_K0":
                continue
            print(f"START {split}/{arm}", flush=True)
            with (HERE / f"{split}_{arm}.log").open("x") as log:
                subprocess.run([sys.executable, "-u", str(HERE / "run.py"), "run", "--split", split,
                                "--arm", arm], cwd=ROOT, stdout=log, stderr=subprocess.STDOUT, check=True)
            print(f"COMPLETE {split}/{arm}", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("command", choices=["prepare", "run", "batch"])
    parser.add_argument("--split", choices=["development", "fresh"])
    parser.add_argument("--arm", choices=ARMS)
    args = parser.parse_args()
    if args.command == "prepare":
        prepare()
    elif args.command == "batch":
        batch()
    else:
        run(args.split, args.arm)
