"""Replay development openings natively; shadow the new tree beside the submitted incumbent.

From RSI-STAR: SMAC_skills/sc2_skill_adapter/.venv/bin/python \
    hierarchical_coevolution/plans/protoss_split_muster/validate.py --workers 20
"""
import argparse
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
import gzip
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile


HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
TACTICS = ROOT / "artifacts/team_tactics_20261119"
HISTORY = ROOT / "artifacts/vision_advance_20261120/eval"
DEV = ("D1", "D2", "R")


def read(path):
    return json.loads(path.read_text())


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def write(path, value):
    path.write_text(json.dumps(value, indent=2, sort_keys=True) + "\n")


class Shadow:
    def __init__(self, seed):
        from split_muster import TeamPolicy as Incumbent
        from tree import TeamPolicy as Tree
        self.old = Incumbent("split_muster")
        self.new = Tree("split_muster_tree")
        self.short_wait = Tree("split_muster_tree", {"ready_wait_steps": 1})
        self.seed = seed
        self.steps = 0
        self.phases = Counter()
        self.first_wait_change = None
        self.release = None

    def act(self, payload, original):
        self.steps += 1
        old = self.old.act(payload, original.copy())
        proposed = self.new.act(payload, original.copy())
        assert proposed == old, (self.seed, self.steps, "commands", old, proposed)
        branch = self.old.telemetry["controller"]
        for name in ("controller", "initial_allied_diameter"):
            assert self.old.telemetry[name] == self.new.telemetry[name], (name, self.seed, self.steps)
        controller = self.old.controller
        if branch == "muster_contact":
            for name in ("phase", "age", "ready_age", "anchor", "slots"):
                assert getattr(controller.muster, name) == getattr(self.new, name), (name, self.seed, self.steps)
            combat = controller.combat
            if self.new.phase == "combat" and self.release is None:
                state = payload["state"]
                live = {a: u for a, u in state["allies"].items() if u["alive"]}
                n_can_attack = sum(any(r["smac_attack_available"] for r in state["relations"][a].values()) for a in live)
                if self.new.ready_age and n_can_attack >= 2:
                    reason = "attackers"
                elif self.new.ready_age >= 8:
                    reason = "wait"
                elif self.new.age > 30:
                    reason = "timeout"
                else:
                    assert len(live) < 3
                    reason = "survivors"
                self.release = dict(step=self.steps, count=len(live), reason=reason)
        else:
            assert self.new.phase == "combat" and not self.new.slots, (self.seed, self.steps)
            combat = controller
        assert combat.last_focus == self.new.combat.last_focus, (self.seed, self.steps, "focus")
        self.phases[branch + "/" + self.new.phase] += 1
        if self.first_wait_change is None:
            altered = self.short_wait.act(payload, original.copy())
            if self.short_wait.phase != self.new.phase:
                assert self.new.phase == "muster" and self.short_wait.phase == "combat"
                assert 1 <= self.new.ready_age < 8
                self.first_wait_change = dict(seed=self.seed, step=self.steps, ready_age=self.new.ready_age,
                                              incumbent=old, alternative=altered)
            else:
                assert altered == old, (self.seed, self.steps, "pre-intervention")
        return old


def one(split, index, folder):
    sys.path[:0] = [str(TACTICS), str(TACTICS / "eval"),
                    str(ROOT / "artifacts/route_return_v2_20261119/evaluation")]
    from evaluate import previous_helpers
    prior = previous_helpers().prior
    sys.path.insert(0, str(ROOT / "artifacts/timing_cycle_20261119/runtime"))
    from timing_runtime import CONTRACT, make_policy
    from team_match import TeamMatch

    manifest = HISTORY / "manifests" / (split + ".json")
    config = read(manifest)
    scene = config["episodes"][index-1]
    base = HISTORY / "games" / split / "split_muster" / f"{index:03d}"
    receipt = read(base / "completion.json")
    trace_folder = base / str(receipt["attempt"])
    result_file = trace_folder / "result.json"
    assert read(trace_folder / "exit.json")["code"] == 0 and sha(result_file) == receipt["sha"]
    archive = read(result_file)
    episode = archive["episode"]
    assert archive["arm_sha"] == sha(HISTORY / "arms/split_muster.json")
    assert archive["manifest_sha"] == sha(manifest) and archive["split"] == split and archive["scene"] == index
    assert archive["trace_sha"] == sha(trace_folder / "trace.jsonl.gz")
    assert sha(trace_folder / "episode.SC2Replay") == archive["archive"]["replay_sha256"] == episode["replay_sha256"]
    assert episode["complete"] and episode["balance_audit"]["passed"]
    assert (episode["sc2_seed"], episode["scenario_sha256"]) == (scene["sc2_seed"], scene["sha256"])
    shadow = Shadow(scene["sc2_seed"])
    match = TeamMatch(scene, config["env_args"], folder, read(CONTRACT), make_policy("K1"),
                      plan="injured", rng_seed=scene["sc2_seed"])
    match.team = shadow
    try:
        with gzip.open(trace_folder / "trace.jsonl.gz", "rt") as stream:
            for line in stream:
                expected = json.loads(line)
                row, _ = match.step()
                assert row["before_sha256"] == expected["before"] and row["p0"] == expected["p0"]
                assert row["masks"] == expected["masks"] and row["actions"] == expected["actions"]
                assert row["native_submissions"] == expected["native"] and not row["observation_errors"]
                assert shadow.steps == expected["step"] and match.done == expected["done"]
        assert match.done
        replay = folder / "episode.SC2Replay"
        end = match.finish(replay)
        assert prior.verify_replay(replay, end["steps"])["replay_sha256"] == sha(replay)
        for name in ("outcome", "steps", "initial_state_sha256", "sc2_seed", "scenario_sha256", "complete"):
            assert episode[name] == end[name], (name, scene["sc2_seed"])
        assert end["balance_audit"]["passed"]
        write(folder / "audit.json", dict(outcome=end["outcome"], steps=shadow.steps, phases=shadow.phases,
              release=shadow.release, has_colossus="colossus" in scene["episode_config"]["team_gen"]["ally_team"],
              wait_change=shadow.first_wait_change, original_receipt=receipt["sha"]))
    finally:
        match.close()


def replay(job):
    split, index = job
    env = dict(os.environ, SC2PATH=str(ROOT / "StarCraftII"), OMP_NUM_THREADS="1",
               MKL_NUM_THREADS="1", OPENBLAS_NUM_THREADS="1", PYTHONDONTWRITEBYTECODE="1")
    for attempt in range(1, 5):
        with tempfile.TemporaryDirectory(prefix="protoss-tree-") as d:
            proc = subprocess.run([sys.executable, str(__file__), "--one", split, str(index), d],
                                  cwd=ROOT, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, env=env)
            if proc.returncode == 0:
                data = read(Path(d) / "audit.json")
                data["attempt"] = attempt
                return split, data
            tail = proc.stdout.decode(errors="replace")[-3500:]
            if not any(s in tail.lower() for s in ("timed out", "socket", "connection", "port already", "sc2 instance already exited")):
                break
    raise RuntimeError((split, index, tail))


def validate(workers, output):
    protocol = read(HISTORY / "protocol.json")
    arm = HISTORY / "arms/split_muster.json"
    assert sha(arm) == protocol["controls"]["split_muster"]
    for rel, digest in read(arm)["sources"].items():
        assert sha(ROOT / rel) == digest, rel
    jobs = []
    for split in DEV:
        manifest = HISTORY / "manifests" / (split + ".json")
        assert sha(manifest) == protocol["manifests"][split]
        jobs.extend((split, i+1) for i, _ in enumerate(read(manifest)["episodes"]))
    phases, outcomes = Counter(), Counter()
    receipts, examples = [], []
    groups = {k: Counter() for k in ("with_colossus", "without_colossus")}
    retries = 0
    with ThreadPoolExecutor(max_workers=workers) as pool:
        for n, (split, row) in enumerate(pool.map(replay, jobs), 1):
            outcomes[row["outcome"]] += 1
            phases.update(row["phases"])
            if row["release"]:
                group = groups["with_colossus" if row["has_colossus"] else "without_colossus"]
                group["games"] += 1
                group["all_five_on_release"] += int(row["release"]["count"] == 5)
                group[row["release"]["reason"]] += 1
                group["wins"] += int(row["outcome"] == "win")
            receipts.append(row["original_receipt"])
            retries += row["attempt"]-1
            if row["wait_change"]:
                examples.append(row["wait_change"])
            if n % 64 == 0:
                print(n, "games checked", flush=True)
    assert examples and any(r["incumbent"] != r["alternative"] for r in examples)
    ordered_receipts = hashlib.sha256("\n".join(receipts).encode()).hexdigest()
    output_data = dict(comparison="Same native match, original submitted, paired tree in shadow. Each actual step also matched the archived original trace.",
                       games=len(jobs), splits={s:sum(split == s for split, _ in jobs) for s in DEV},
                       protocol_sha=sha(HISTORY / "protocol.json"), arm_sha=sha(arm),
                       source_hashes={f.name:sha(f) for f in (HERE/"parameters.json", HERE/"tree.py", Path(__file__))},
                       ordered_original_results_sha=ordered_receipts, outcomes=outcomes, decision_frames=sum(phases.values()),
                       joint_orders_components=5*sum(phases.values()), phase_frames=phases, mismatches=0,
                       first_muster_release=groups,
                       sensitivity=dict(override={"ready_wait_steps":1}, phase_changes=len(examples),
                                        action_changes=sum(r["incumbent"] != r["alternative"] for r in examples),
                                        example=next(r for r in examples if r["incumbent"] != r["alternative"]),
                                        scope="Shadowed only to first phase difference; no alternative outcome claimed."),
                       transient_retries=retries)
    write(output, output_data)
    print(output, flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--workers", type=int, default=20)
    parser.add_argument("--output", type=Path, default=HERE/"validation.json")
    parser.add_argument("--one", nargs=3, metavar=("SPLIT", "SCENE", "FOLDER"))
    args = parser.parse_args()
    if args.one:
        s, i, d = args.one
        assert s in DEV
        one(s, int(i), Path(d))
    else:
        validate(args.workers, args.output)
