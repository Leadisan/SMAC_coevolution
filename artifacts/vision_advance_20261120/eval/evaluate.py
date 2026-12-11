"""Native paired whole-game evaluation of a frozen no-retreat deployment."""
from collections import Counter
import hashlib
import os
from pathlib import Path
import sys

HERE = Path(__file__).resolve().parent
STUDY = HERE.parent
ROOT = STUDY.parents[1]
PREVIOUS = ROOT / "artifacts/vision_command_20261120"
OLD_EVAL = PREVIOUS / "eval"
DIAGNOSTICS = PREVIOUS / "diagnostics"
sys.path.insert(0, str(OLD_EVAL))
import experiment as previous
from results import checked, comparison

run = previous.run
read, sha, verify, write, pins = run.read, run.sha, run.verify, run.write, run.pins
run.native.HERE = run.HERE = HERE
run.native.STUDY = STUDY
run.SIZES = previous.SIZES
run.__file__ = str(Path(__file__).resolve())
BASE, RETREAT, SCOUT, ADVANCE = "split_muster", "screen_refined", "scout_only", "advance"
DEV = ("D1", "D2", "R")
BLIND = ("A", "B")


def link(source, target):
    target.parent.mkdir(exist_ok=True, parents=True)
    if not target.is_symlink():
        target.symlink_to(os.path.relpath(source, target.parent))
    assert target.resolve(strict=True) == source.resolve(strict=True)


def prepare():
    old = read(OLD_EVAL / "protocol.json")
    assert not read(OLD_EVAL / "development_decision.json")["confirmation_games"]
    for split in DEV + BLIND:
        link(OLD_EVAL / "manifests" / f"{split}.json", run.manifest(split))
        assert old["manifest_hashes"][split] == sha(run.manifest(split))
    for arm, source in ((BASE, OLD_EVAL), (RETREAT, OLD_EVAL), (SCOUT, DIAGNOSTICS)):
        link(source / "arms" / f"{arm}.json", run.arm_path(arm))
        verify(read(run.arm_path(arm))["sources"])
        for split in (("R",) if arm == SCOUT else DEV):
            link(source / "games" / split / arm, HERE / "games" / split / arm)
    sources = pins(Path(__file__).resolve(), OLD_EVAL / "experiment.py",
                   previous.PREVIOUS / "run.py", previous.OLD / "native.py",
                   previous.OLD / "team_match.py", previous.OLD / "results.py",
                   OLD_EVAL / "protocol.json", OLD_EVAL / "development_decision.json",
                   DIAGNOSTICS / "summary.json")
    write(HERE / "protocol.json", dict(
        frozen_utc=run.utc(), environment=old["env"], sizes=run.SIZES,
        sources=sources, manifests=old["manifest_hashes"],
        controls={a:sha(run.arm_path(a)) for a in (BASE, RETREAT, SCOUT)},
        development="D1, D2 and R all appeared in the previous experiment and are known development openings. One frozen candidate, no tuning on these outcomes.",
        primary="Wins vs split_muster. Positive pooled D1+D2, neither half negative, positive R, observed native front under pressure and actual covering fire, no tactical retreats while engaged. If all pass, confirm against original baseline on previously unplayed A+B (400 pairs); admit only if total improves and exact paired two-sided McNemar p<0.05.",
        secondary="Vs refined retreat plan on D1/D2/R. Vs scout-only on R to isolate changed visible-contact commands. Compare whole-game winners, wins gained/lost and paired bootstrap 95 percent CIs; draws stay in denominator.",
        controls_reuse="Previously played native control games referenced by relative symlinks and verified by receipt, replay, trace, balance, seed/configuration and shared initial state and prefix at reporting time."))


def freeze():
    guard_sources = read(HERE / "protocol.json")["sources"]
    verify(guard_sources)
    code = STUDY / "advance.py"
    sources = {**read(run.arm_path(RETREAT))["sources"], **pins(code)}
    verify(sources)
    write(run.arm_path(ADVANCE), dict(module=str(code.relative_to(ROOT)), variant=ADVANCE, sources=sources))
    write(HERE / "frozen.json", dict(arm=ADVANCE, arm_sha=sha(run.arm_path(ADVANCE)), protocol=sha(HERE / "protocol.json"), utc=run.utc()))


def guard(split, arm):
    p = read(HERE / "protocol.json")
    assert sha(run.manifest(split)) == p["manifests"][split]
    verify(p["sources"])
    assert sha(run.arm_path(arm)) == (read(HERE / "frozen.json")["arm_sha"] if arm == ADVANCE else p["controls"][arm])
    verify(read(run.arm_path(arm))["sources"])
    if split in BLIND:
        release = read(HERE / "selected.json")
        assert arm in (BASE, ADVANCE) and release["arm_sha"] == sha(run.arm_path(ADVANCE))

run.guard = guard


def first_difference(a, b):
    for row, other in zip(a, b):
        assert (row["before"], row["masks"], row["p0"]) == (other["before"], other["masks"], other["p0"])
        if row["actions"] != other["actions"]:
            return row["step"]
    assert len(a) == len(b)


def report(scope):
    splits = BLIND if scope == "confirmation" else DEV
    codes, digest, by_control = Counter(), hashlib.sha256(), {}
    arm_count = Counter()
    for split in splits:
        controls = ([BASE] if scope == "confirmation" else [BASE, RETREAT] + ([SCOUT] if split == "R" else []))
        for arm in [*controls, ADVANCE]:
            guard(split, arm)
        for index, scene in enumerate(read(run.manifest(split))["episodes"], 1):
            games = {}
            for arm in [*controls, ADVANCE]:
                games[arm] = checked(split, arm, index, scene)
                folder = run.home(split, arm, index)
                rc = read(folder / "completion.json")
                digest.update((sha(folder / "completion.json") + rc["sha"] + "\n").encode())
                codes.update(read(p)["code"] for p in folder.glob("*/exit.json"))
                arm_count[arm] += 1
            candidate, trajectory = games[ADVANCE]
            for arm in controls:
                control, ref = games[arm]
                assert control["initial_state_sha256"] == candidate["initial_state_sha256"]
                first = first_difference(ref, trajectory)
                if first is None:
                    assert control["outcome"] == candidate["outcome"]
                record = dict(split=split, scene=index, seed=scene["sc2_seed"],
                              baseline=control["outcome"], candidate=candidate["outcome"],
                              actual_first_divergence=first, overrides=int(first is not None))
                by_control.setdefault(arm, []).append(record)
    assert codes[0] == sum(arm_count.values())
    reports = {}
    for control, rows in by_control.items():
        results = {}
        for group, members in [("all",splits), ("D1_D2",("D1","D2")), *((s,(s,)) for s in splits)]:
            data = [r for r in rows if r["split"] in members]
            if data:
                results[group] = comparison(data)
        reports[control] = results
    folder = HERE / "reports"
    write(folder / f"{scope}_pairs.json", by_control)
    write(folder / f"{scope}.json", dict(comparisons=reports, unique_native_games=arm_count,
          exit_codes=codes, receipt_digest=digest.hexdigest(),
          sources=pins(folder / f"{scope}_pairs.json", HERE / "frozen.json", HERE / "protocol.json")))
    print({c:{g:(v['baseline'].get('win',0),v['candidate'].get('win',0),v['gained'],v['lost']) for g,v in x.items()} for c,x in reports.items()},flush=True)
    if scope == "development":
        nets = {s:reports[BASE][s]["net"] for s in ("D1","D2","D1_D2","R")}
        passes = min(nets["D1"],nets["D2"]) >= 0 and min(nets["D1_D2"],nets["R"]) > 0
        write(HERE / "development_gate.json",dict(nets=nets, win_gate=passes, confirmation_if_behavior_verified=passes))
    return reports


def release(audit):
    assert read(HERE / "development_gate.json")["win_gate"]
    path = (STUDY / audit).resolve()
    assert path.is_relative_to(STUDY) and read(path)["contract_passed"]
    assert all(not (HERE / "games" / split).exists() for split in BLIND)
    write(HERE / "selected.json", dict(utc=run.utc(), arm_sha=sha(run.arm_path(ADVANCE)),
          evidence=pins(path, HERE / "development_gate.json", HERE / "reports/development.json")))


if __name__ == "__main__":
    op, *args = sys.argv[1:]
    if op == "one":
        s, a, i, d = args
        guard(s, a)
        run.native.one(s, a, int(i), Path(d))
    else:
        {"prepare":prepare, "freeze":freeze, "batch":run.batch, "report":report, "release":release}[op](*args)
