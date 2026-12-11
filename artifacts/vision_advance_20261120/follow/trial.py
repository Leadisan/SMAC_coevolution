"""Known-development follow-up changing only the rear out-of-range advance limit."""
from collections import Counter
import hashlib
from pathlib import Path
import sys

HERE = Path(__file__).resolve().parent
STUDY = HERE.parent
MAIN = STUDY / "eval"
sys.path.insert(0, str(MAIN))
import evaluate as parent
# The pinned old native simulator imports a different "evaluate" module at runtime.
sys.modules.pop("evaluate", None)
run = parent.run
run.native.HERE = run.HERE = HERE
run.__file__ = str(Path(__file__).resolve())
read, sha, verify, write, pins = run.read, run.sha, run.verify, run.write, run.pins
BASE, ORIGINAL, FOLLOW = parent.BASE, parent.ADVANCE, "follow_step"
DEV, BLIND = parent.DEV, parent.BLIND


def prepare():
    decisions = read(MAIN / "decision.json")
    assert not decisions["confirmed"] and not decisions["confirmation_games"]
    for s in DEV + BLIND:
        parent.link(MAIN / "manifests" / (s+".json"),run.manifest(s))
    for arm in (BASE,ORIGINAL):
        parent.link(MAIN / "arms" / (arm+".json"),run.arm_path(arm))
        verify(read(run.arm_path(arm))["sources"])
        for s in DEV:
            parent.link(MAIN / "games" / s / arm, HERE / "games" / s / arm)
    write(HERE / "protocol.json",dict(utc=run.utc(), environment=read(MAIN/"protocol.json")["environment"],
          sizes=run.SIZES, arms={a:sha(run.arm_path(a)) for a in (BASE,ORIGINAL)},
          manifests={s:sha(run.manifest(s)) for s in DEV+BLIND},
          diagnostic="Explicitly post-hoc: all D1/D2/R prior development scores and associated traces known. Confirmatory scenes A and B have never been run.",
          modification="Starting from frozen advance, relax only the rear advance constraint that prevents approaching a visible target beyond shooting range when a front Zealot sets a nearer line. Same scouts, front attacks, hit-triggered rear targeting and no tactical withdrawal.",
          primary="All 256 development openings, paired with advance and split_muster. Check native prefix, action legality and replay. Baseline upgrade only if pooled wins vs split_muster increase, all D1/D2/R differences are nonnegative, and behavioral audit passes. Otherwise diagnostic only and do not play A/B.",
          confirmation="If selected, run both original split_muster and follow_step on all 400 reserved A/B games from scratch. Only positive paired whole-game win delta and exact two-sided McNemar p<0.05 allow admission.",
          sources=pins(Path(__file__).resolve(),MAIN/"evaluate.py",MAIN/"decision.json",MAIN/"protocol.json",
                       MAIN/"reports/development_subgroups.json",parent.previous.OLD/"results.py",parent.previous.OLD/"native.py")))


def freeze():
    module = STUDY/"follow_step.py"
    sources = {**read(run.arm_path(ORIGINAL))["sources"],**pins(module)}
    verify(sources)
    write(run.arm_path(FOLLOW),dict(module=str(module.relative_to(parent.ROOT)),variant=FOLLOW,sources=sources))
    write(HERE/"frozen.json",dict(utc=run.utc(),arm_sha=sha(run.arm_path(FOLLOW)),protocol_sha=sha(HERE/"protocol.json")))


def guard(split,arm):
    p=read(HERE/"protocol.json")
    assert sha(run.manifest(split))==p["manifests"][split]
    assert sha(run.arm_path(arm))==(read(HERE/"frozen.json")["arm_sha"] if arm==FOLLOW else p["arms"][arm])
    verify(p["sources"]); verify(read(run.arm_path(arm))["sources"])
    if split in BLIND:
        release=read(HERE/"selected.json")
        assert release["arm_sha"]==sha(run.arm_path(FOLLOW)) and arm in (BASE,FOLLOW)

run.guard=guard


def report(scope):
    assert scope in ("development","confirmation")
    splits=DEV if scope=="development" else BLIND
    controls=(BASE,ORIGINAL) if scope=="development" else (BASE,)
    records={a:[] for a in controls};attempts=Counter();digest=hashlib.sha256()
    for split in splits:
        for a in (*controls,FOLLOW):guard(split,a)
        for idx,scene in enumerate(read(run.manifest(split))["episodes"],1):
            records_for_scene={}
            for a in (*controls,FOLLOW):
                records_for_scene[a]=parent.checked(split,a,idx,scene)
                path=run.home(split,a,idx)
                rc=read(path/"completion.json")
                attempts.update(read(f)["code"] for f in path.glob("*/exit.json"))
                digest.update((sha(path/"completion.json")+rc["sha"]+"\n").encode())
            candidate, ct=records_for_scene[FOLLOW]
            for a in controls:
                ep,t=records_for_scene[a]
                assert ep["initial_state_sha256"]==candidate["initial_state_sha256"]
                first=parent.first_difference(t,ct)
                if first is None:assert ep["outcome"]==candidate["outcome"]
                records[a].append(dict(split=split,scene=idx,seed=scene["sc2_seed"],baseline=ep["outcome"],
                    candidate=candidate["outcome"],actual_first_divergence=first,overrides=int(first is not None)))
    total=sum(run.SIZES[s] for s in splits)
    assert attempts[0]==(len(controls)+1)*total
    result={a:{"all":parent.comparison(rows)} for a,rows in records.items()}
    groups=[(s,(s,)) for s in splits]
    if scope=="development":groups.append(("D1_D2",("D1","D2")))
    for a,rows in records.items():
        for group,parts in groups:result[a][group]=parent.comparison([r for r in rows if r["split"] in parts])
    write(HERE/(scope+"_pairs.json"),records)
    write(HERE/(scope+".json"),dict(comparisons=result,unique_complete=(len(controls)+1)*total,
          return_codes=attempts,receipt_digest=digest.hexdigest(),source=pins(HERE/"frozen.json",HERE/(scope+"_pairs.json"))))
    print({c:{g:(v["baseline"].get("win",0),v["candidate"].get("win",0),v["gained"],v["lost"]) for g,v in items.items()} for c,items in result.items()})
    if scope=="development":
        nets={s:result[BASE][s]["net"] for s in ("all",*splits)}
        ok=(nets["all"]>0 and min(nets[s] for s in splits)>=0)
        write(HERE/"development_gate.json",dict(win_gate=ok,net_vs_split_muster=nets))
        if not ok:
            assert not any((HERE/"games"/s).exists() for s in BLIND)
            write(HERE/"decision.json",dict(retain=BASE,selected=None,independent_games=0,evidence=pins(HERE/"development.json",HERE/"development_gate.json")))
    else:
        score=result[BASE]["all"]
        write(HERE/"decision.json",dict(retain=FOLLOW if score["net"]>0 and score["mcnemar_two_sided"]<.05 else BASE,
              independent_games=800,evidence=pins(HERE/"selected.json",HERE/"confirmation.json")))


def release(audit_path):
    p=(STUDY/audit_path).resolve()
    assert p.is_relative_to(STUDY) and read(p)["contract_passed"] and read(HERE/"development_gate.json")["win_gate"]
    assert all(not (HERE/"games"/s).exists() for s in BLIND)
    write(HERE/"selected.json",dict(utc=run.utc(),arm_sha=sha(run.arm_path(FOLLOW)),evidence=pins(HERE/"development.json",p)))


if __name__=="__main__":
    op,*args=sys.argv[1:]
    if op=="one":
        s,a,i,d=args
        guard(s,a);run.native.one(s,a,int(i),Path(d))
    else:{"prepare":prepare,"freeze":freeze,"batch":run.batch,"report":report,"release":release}[op](*args)
