"""R-only, nonselectable stage ablations of the frozen upper-level policy."""
from collections import Counter
from itertools import combinations
import json
import os
from pathlib import Path
import sys

HERE = Path(__file__).resolve().parent
PRIMARY = HERE.parent / "eval"
sys.path.insert(0, str(PRIMARY))
import experiment as main
from experiment import ROOT, pins, read, sha, utc, verify, write
from results import checked, comparison
import numpy as np

BASE, BOTH = "split_muster", "screen_refined"
SCOUT, COMBAT = "scout_only", "combat_only"
ARMS = (BASE,SCOUT,COMBAT,BOTH)
run = main.run
run.native.HERE = HERE
run.native.STUDY = HERE.parent
run.HERE = HERE
run.SIZES = {"R":128}
run.__file__ = str(Path(__file__).resolve())


def guard(split, arm):
    if split != "R" or arm not in ARMS:
        raise ValueError((split, arm))
    p = read(HERE / "protocol.json")
    assert sha(run.manifest(split)) == p["manifest"]
    assert sha(run.arm_path(arm)) == p["arms"][arm]
    verify(p["sources"])
    verify(read(run.arm_path(arm))["sources"])


run.guard = guard


def link(source, dest):
    dest.parent.mkdir(exist_ok=True, parents=True)
    if not dest.is_symlink():
        dest.symlink_to(os.path.relpath(source,dest.parent))
    assert dest.resolve()==source.resolve()


def prepare():
    link(PRIMARY/"manifests/R.json", run.manifest("R"))
    sources = read(PRIMARY/"arms"/(BOTH+".json"))["sources"]
    verify(sources)
    for arm in (BASE,BOTH):
        link(PRIMARY/"arms"/(arm+".json"),run.arm_path(arm))
        link(PRIMARY/"games/R"/arm,HERE/"games/R"/arm)
    for arm in (SCOUT,COMBAT):
        write(run.arm_path(arm),dict(module=str((HERE/"stages.py").relative_to(ROOT)),variant=arm,
              sources={**sources, **pins(HERE/"stages.py")}))
    write(HERE/"protocol.json",dict(utc=utc(),scope="R development only; no selection or confirmation",
          switches={"scout_only":"only R2 search without visible enemies",
                    "combat_only":"only R2 with visible enemies, including hold/withdraw/return"},
          n=128,manifest=sha(run.manifest("R")),arms={a:sha(run.arm_path(a)) for a in ARMS},
          sources=pins(Path(__file__).resolve(),PRIMARY/"experiment.py",main.PREVIOUS/"run.py",
                       main.OLD/"native.py",main.OLD/"results.py",main.OLD/"team_match.py")))


def report():
    for a in ARMS:
        guard("R",a)
    fields = Counter()
    attempts = {a:Counter() for a in ARMS}
    changes = {a:Counter() for a in (SCOUT,COMBAT)}
    data = {pair:[] for pair in combinations(ARMS,2)}
    wins, by_scene = Counter(), []
    for i,sc in enumerate(read(run.manifest("R"))["episodes"],1):
        results = {}
        starts = set()
        for arm in ARMS:
            ep,rows = checked("R",arm,i,sc)
            starts.add(ep["initial_state_sha256"])
            result = ep["outcome"]
            results[arm]=(result,rows)
            wins[arm]+=result=="win"
            for attempt in run.home("R",arm,i).glob("*/exit.json"):
                attempts[arm][read(attempt)["code"]]+=1
            if arm in (SCOUT,COMBAT):
                for r in rows:
                    visible=bool(r["visible_enemies"])
                    enabled=visible==(arm==COMBAT)
                    different=r["actions"]!=r["tactic"]["base_orders"]
                    fields[arm+"_disabled_frames"]+=not enabled
                    if different:
                        assert enabled, (i,arm,r["step"])
                        changes[arm][r["tactic"]["phase"]]+=1
        assert len(starts)==1
        by_scene.append(dict(seed=sc["sc2_seed"],results={k:v[0] for k,v in results.items()}))
        for (a,b),rows in data.items():
            oa,ta=results[a];ob,tb=results[b]
            first=None
            for old,new in zip(ta,tb):
                assert (old["before"],old["masks"],old["p0"])==(new["before"],new["masks"],new["p0"])
                if old["actions"]!=new["actions"]:
                    first=old["step"];break
            if first is None:
                assert len(ta)==len(tb) and oa==ob
            rows.append(dict(seed=sc["sc2_seed"],baseline=oa,candidate=ob,actual_first_divergence=first,
                             overrides=int(first is not None)))
    diffs=np.array([int(r["results"][BOTH]=="win")-int(r["results"][COMBAT]=="win")
                    -int(r["results"][SCOUT]=="win")+int(r["results"][BASE]=="win") for r in by_scene])
    interaction_boot=np.random.default_rng(12037).choice(diffs,(30000,len(diffs))).mean(axis=1)
    pairs={a+"_to_"+b:comparison(rows) for (a,b),rows in data.items()}
    interactions=dict(net=int(diffs.sum()),rate=float(diffs.mean()),
                      paired_ci95=np.quantile(interaction_boot,[.025,.975]).tolist())
    write(HERE/"pairs.json",{a+"_to_"+b:rows for (a,b),rows in data.items()})
    write(HERE/"summary.json",dict(n=len(by_scene),wins=dict(wins),paired=pairs,interaction=interactions,
          audited_disabled=dict(fields),enabled_changed_frames=changes,attempts=attempts,
          sources=pins(HERE/"protocol.json",HERE/"pairs.json"),by_scene=by_scene))
    print(wins,interactions,[(k,v["gained"],v["lost"]) for k,v in pairs.items()],flush=True)


if __name__=="__main__":
    op,*args=sys.argv[1:]
    if op=="prepare":prepare()
    elif op=="batch":run.batch("R",SCOUT+","+COMBAT,args[0])
    elif op=="one":
        split,arm,i,folder=args
        guard(split,arm);run.native.one(split,arm,int(i),Path(folder))
    elif op=="report":report()
