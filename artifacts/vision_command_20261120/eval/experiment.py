"""Frozen paired native evaluation of the proposed vision, cover and retreat plan."""
import os
import sys
from collections import Counter
from pathlib import Path


HERE = Path(__file__).resolve().parent
STUDY = HERE.parent
ROOT = STUDY.parents[1]
PREVIOUS = ROOT / "artifacts/team_opt_20261119/eval"
sys.path.insert(0, str(PREVIOUS))
import run
import report as reporting
from run import ADAPTER, OLD, arm_path, home, manifest, pins, read, sha, utc, verify, write


SEEDS = {"D1":120100000,"D2":120200000,"R":120300000,"A":120400000,"B":120500000}
SIZES = {"D1":64,"D2":64,"R":128,"A":200,"B":200}
BASE = "split_muster"
FIRST = "screen_command"
SECOND = "screen_refined"


def prepare():
    sys.path.insert(0, str(ADAPTER))
    from bridge.scenarios import generate_manifest, validate_manifest
    historic = read(ROOT / "artifacts/timing_cycle_20261119/evaluation/history.json")
    artifacts = ROOT / "artifacts"
    for directory, subdirs, names in os.walk(artifacts):
        subdirs[:] = [name for name in subdirs if name not in ("games","__pycache__") and Path(directory,name) != STUDY]
        for name in names:
            path = Path(directory,name)
            if path.suffix != ".json" or ("manifest" not in name and path.parent.name != "manifests"):
                continue
            obj = read(path)
            if isinstance(obj,dict) and obj.get("episodes") and isinstance(obj["episodes"][0],dict) and "episode_config" in obj["episodes"][0]:
                historic.update(pins(path))
    seeds, configs = set(), set()
    for name in historic:
        for episode in read(ROOT/name)["episodes"]:
            seeds.add(episode["sc2_seed"])
            configs.add(episode["sha256"])
    previous_distribution = read(PREVIOUS/"protocol.json")["env"]
    for split,size in SIZES.items():
        scenes = generate_manifest(previous_distribution,size,SEEDS[split])
        validate_manifest(scenes)
        for episode in scenes["episodes"]:
            assert episode["sc2_seed"] not in seeds and episode["sha256"] not in configs
            seeds.add(episode["sc2_seed"])
            configs.add(episode["sha256"])
        write(manifest(split),scenes)
    lock = PREVIOUS/"arms"/f"{BASE}.json"
    incumbent = read(lock)
    verify(incumbent["sources"])
    write(arm_path(BASE),incumbent)
    write(HERE/"previous_manifests.json",historic)
    write(HERE/"protocol.json",dict(
        utc=utc(),baseline=sha(arm_path(BASE)),env=previous_distribution,sizes=SIZES,
        manifest_hashes={s:sha(manifest(s)) for s in SIZES},prior_manifests=len(historic),
        historical_sha=sha(HERE/"previous_manifests.json"),
        sources=pins(Path(__file__).resolve(),PREVIOUS/"run.py",PREVIOUS/"report.py",OLD/"native.py",OLD/"results.py",OLD/"team_match.py",lock),
        first="Screen one GLM proposal on D1+D2. Require positive pooled net wins, neither half negative, and verified contract compliance with at least one observed multi-actor retreat.",
        second="If the first fails, at most one development-trajectory-guided revision. Require positive net in original D1+D2 and fresh 128 R, plus same behavioral evidence. Unsuccessful candidates remain diagnostic.",
        confirmation="Exactly one selected policy. Complete all 400 native paired A+B scenarios, no reuse in tuning. Positive paired win delta and two-sided exact McNemar p<0.05 for upgrade. Draws remain in denominator; 95% Wilson win rate and paired scene bootstrap interval.",
    ))


def register(arm, module, *dependencies):
    if arm not in (FIRST,SECOND):
        raise ValueError(arm)
    files = [(STUDY/file).resolve() for file in (module,*dependencies)]
    if not all(file.is_relative_to(STUDY) for file in files):
        raise ValueError("Use study-local files; the baseline closure is already pinned.")
    sources = {**read(arm_path(BASE))["sources"], **pins(*files)}
    verify(sources)
    write(arm_path(arm),dict(module=str(files[0].relative_to(ROOT)),variant=arm,sources=sources))


def guard(split, arm):
    study = read(HERE/"protocol.json")
    assert sha(manifest(split)) == study["manifest_hashes"][split]
    verify(study["sources"])
    verify(read(arm_path(arm))["sources"])
    if split == "R" and arm not in (BASE,SECOND):
        raise ValueError("Replication is reserved for a revision")
    if split in ("A","B") and arm != BASE:
        selected = read(HERE/"selected.json")
        assert selected["arm"] == arm and selected["arm_sha"] == sha(arm_path(arm))


def release(arm, audit_file):
    directory = HERE/"reports"/arm
    development = read(directory/"development.json")
    behavior_path = (STUDY/audit_file).resolve()
    assert behavior_path.is_relative_to(STUDY)
    behavior = read(behavior_path)
    assert behavior["arm"] == arm and behavior["contract_passed"] and behavior["natural_joint_retreat_episodes"] >= 1
    assert development["net"] > 0 and development["n"] == 128
    audit_splits = {"D1","D2"}
    files = [behavior_path,directory/"development.json"]
    if arm == FIRST:
        assert all(part["net"] >= 0 for part in development["strata"]["split"].values())
    elif arm == SECOND:
        fresh = read(directory/"R.json")
        assert fresh["n"] == 128 and fresh["net"] > 0
        audit_splits.add("R")
        files.append(directory/"R.json")
    else:
        raise ValueError(arm)
    assert set(behavior["splits"]) == audit_splits
    write(HERE/"selected.json",dict(utc=utc(),arm=arm,arm_sha=sha(arm_path(arm)),
          gate_evidence=pins(*files),manifests={s:sha(manifest(s)) for s in SIZES}))


def receipt_audit(scope, arm):
    splits = {"development":("D1","D2"),"R":("R",),"confirmation":("A","B")}[scope]
    reports = HERE/"reports"/arm
    file = reports/f"{scope}.json"
    summary = read(file)
    counts = Counter()
    import hashlib
    digest = hashlib.sha256()
    for s in splits:
        for i in range(1,SIZES[s]+1):
            for a in (BASE,arm):
                loc = home(s,a,i)
                completion = read(loc/"completion.json")
                assert completion["sha"] == sha(loc/str(completion["attempt"])/"result.json")
                counts.update(read(p)["code"] for p in loc.glob("*/exit.json"))
                digest.update((sha(loc/"completion.json")+completion["sha"]+"\n").encode())
    assert counts[0] == 2*summary["n"]
    write(reports/f"{scope}_receipts.json",dict(complete_pairs=summary["n"],attempts=dict(counts),
          ordered_digest=digest.hexdigest(),sources=pins(file,HERE/"protocol.json",arm_path(arm))))


def result(scope, arm):
    summary = reporting.aggregate(scope,arm)
    receipt_audit(scope,arm)
    if scope == "confirmation":
        reporting.seal(arm)
    return summary


run.native.HERE = HERE
run.native.STUDY = STUDY
run.HERE = HERE
run.SIZES = SIZES
run.guard = guard
# Reuse historic batch dispatch but launch these frozen hooks in each child.
run.__file__ = str(Path(__file__).resolve())
reporting.HERE = HERE
reporting.SIZES = SIZES
reporting.guard = guard

if __name__ == "__main__":
    operation,*args = sys.argv[1:]
    if operation == "one":
        split,arm,index,folder = args
        guard(split,arm)
        run.native.one(split,arm,int(index),Path(folder))
    else:
        {"prepare":prepare,"register":register,"batch":run.batch,"report":result,"release":release}[operation](*args)
