"""Exploratory, post-test localization of gains to R6 or R7. Never choose a deployment."""
import argparse
from pathlib import Path
from collections import Counter
import numpy as np
import torch
from .study import DIR, CELLS, read, sha, save_json, old, checkpoint, prepare, LedgerEnv, require
from .audit import validate, check_plan, ledger, compare, effect, holm, REV
from .evaluate import subset, LOCK

OUT=DIR.parent/"v53r_round6_diagnostic_s1540"


def plan():
    panel=prepare()
    lock=read(LOCK)
    g6=sha(checkpoint("guided",6))
    f6=sha(checkpoint("fixed",6))
    require(set(lock["plans"]["fixed_route"].values())=={f6},"expected fixed v6 throughout")
    cfg=dict(scope="Exploratory, proposed after seeing guided_route vs fixed_latest. No replacement of the primary analysis.",
             task="Deploy both R6 models uniformly. Compare with both R7 latest and original four cells.",
             caveat="R6 shares v5 parent. Change from R6 to R7 also includes more training and schedule changes.",
             test=panel["sha256"],source=sha(LOCK),script=sha(Path(__file__)),
             guided_r6=g6,fixed_r6=f6,steps=859592)
    dest=OUT/"diagnostic_lock.json"
    if not dest.exists():
        save_json(dest,cfg)
    require(read(dest)==cfg,"diagnostic drift")
    return cfg,panel


def run(execute,workers):
    cfg,panel=plan()
    require((DIR/"results.json").exists(),"finish primary run first")
    lock=read(LOCK)
    data={key:read(DIR/"blind"/(key+".json")) for key in ("guided_route","fixed_route","guided_latest","fixed_latest")}
    ref=data["guided_route"]
    for key,records in data.items():
        require(records["lock_sha256"]==cfg["source"],"wrong source")
        validate(records,panel,ref)
        check_plan(records,lock["plans"][key],{})
    anchor=cfg["guided_r6"]
    plan6=dict.fromkeys(CELLS,anchor)
    indices=[i for i,e in enumerate(ref["episodes"]) if e["planner_telemetry"]["selected_sha256"]!=anchor]
    rest=subset(panel,indices)
    f=OUT/"guided_r6_remaining.json"
    if not f.exists():
        require(execute and not (OUT/"native").exists(),"no raw file or prior partial run")
        print("Additional R6 trajectories",len(indices),flush=True)
        vec=LedgerEnv(min(workers,len(indices)),OUT/"native",15499000)
        try:
            models={anchor:old.load_model(checkpoint("guided",6))}
            runner=old.MultiSkillRouteRunner(plan6,models,vec.n_envs)
            raw=vec.evaluate_panel(rest,runner,column="test_eval")
            raw.update(indices=indices,diagnostic_sha=sha(OUT/"diagnostic_lock.json"))
            save_json(f,raw)
        finally:
            vec.close()
    d=read(f)
    require(d["indices"]==indices and d["diagnostic_sha"]==sha(OUT/"diagnostic_lock.json"),"wrong new records")
    require(ledger(OUT/"native")==Counter(d["steps"]),"native")
    validate(d,rest)
    check_plan(d,plan6,{})
    extra=dict(zip(indices,d["episodes"],strict=True))
    rows=[extra.get(i,e) for i,e in enumerate(ref["episodes"])]
    old.assert_paired(dict(episodes=rows),ref)
    check_plan(dict(episodes=rows),plan6,{})
    cols={k:np.array(data[v]["outcomes"],int) for k,v in
          (("F6","fixed_route"),("F7","fixed_latest"),("G7","guided_latest"),("full","guided_route"))}
    cols["G6"]=np.array([int(e["won"]) for e in rows])
    report={}
    for g in ["all",*CELLS]:
        mask=np.array([g=="all" or old.ep_cell(e)==g for e in rows])
        w={k:y[mask] for k,y in cols.items()}
        report[g]=dict(n=int(mask.sum()),wins={k:int(y.sum()) for k,y in w.items()},
            G6_F6=compare(w["G6"],w["F6"]),G7_F7=compare(w["G7"],w["F7"]),
            G7_G6=compare(w["G7"],w["G6"]),F7_F6=compare(w["F7"],w["F6"]),
            growth_difference=effect(w["G7"]-w["G6"]-w["F7"]+w["F6"],True))
        print(g,report[g]["n"],report[g]["wins"])
    adj=holm({g+"/"+test:item[test]["p"] for g,item in report.items()
              for test in ("G6_F6","G7_F7","G7_G6","F7_F6")})
    result=dict(conditions=cfg,raw_episodes=len(indices),reused=300-len(indices),groups=report,holm20=adj)
    path=REV/"round6.json"
    if execute and not path.exists():
        save_json(path,result)
    require(read(path)==result,"diagnostic result drift")


if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("action",choices=["plan","evaluate","audit"])
    parser.add_argument("--workers",type=int,default=40)
    args=parser.parse_args()
    torch.set_num_threads(1)
    if args.action=="plan":
        print(plan()[0]["scope"])
    else:
        run(args.action=="evaluate",args.workers)
