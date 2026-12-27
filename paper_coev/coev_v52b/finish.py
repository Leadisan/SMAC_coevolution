"""Finish V52R development, freeze policies, run one sealed evaluation per unique route."""
import argparse
from pathlib import Path
import json
import numpy as np
import torch

from paper_coev.coev_v5.ledger_env import LedgerEnv
from paper_coev.coev_v5.protocol_v5 import sha
from paper_coev.coev_v52.run_v52_coev_main import V52CoordinatorRunner
from paper_coev.protocol import assert_paired, digest, save_json, validate_panel
from paper_coev.vec_env import classify_opening_regime, extract_public_step_info
from .common import CPU, load, paired, plan, read, require
from .measure import check_receipt, key, key_path, measure, route_for
from .stats import effect, holm
from .study import CELLS, DIR, PRIMARY, ROUNDS, cell, choose, controller, train, verify

LOCK = DIR/"test_lock.json"
KINDS = ("fixed","guided")


def continue_training(device):
    verify()
    require(not LOCK.exists(),"test already frozen")
    check_receipt("guided",2)
    if not key_path("guided",2).exists():
        measure("guided",[2])
    state = route_for("guided",2)
    choice = choose(3,dict(previous_goal=read(DIR/"calls/d2/accepted.json")["answer"],
                         previous_route=state["selection"],measurements=state["by_opening"]))
    if not (controller("guided",3).parent/"receipt.json").exists():
        train(3,choice,device)
    if not key_path("guided",3).exists():
        measure("guided",[3])
    route_for("guided",3)


def policies():
    # Absolute model identities remove presentation-only changes from plan comparison.
    plans, weights, evidence = {}, {}, {}
    for kind in KINDS:
        for r in (1,2,3):
            path = check_receipt(kind,r)
            k = sha(path)
            weights.setdefault(k,str(path))
            d = read(key_path(kind,r))
            require(d["model_sha256"]==k,"development vs frozen model drift")
            evidence[str(key_path(kind,r))] = sha(key_path(kind,r))
            if r>1:
                f = DIR/f"decisions/{kind}{r}.json"
                accepted = DIR/f"calls/p_{kind}{r}/accepted.json"
                require(read(f)["selection"] == read(accepted)["answer"],"non-model route")
                evidence[str(f)] = sha(f)
                evidence[str(accepted)] = sha(accepted)
                assert_paired(read(key_path("fixed",1)),d)
                if kind=="guided":
                    rec = read(path.parent/"receipt.json")
                    steps, seed = ROUNDS[r]
                    require(rec["ledger"]["combat"]==sum(rec["ledger"].values())==steps and rec["seed"]==seed,
                            "budget or seed mismatch")
                    choice = DIR/f"calls/d{r}/accepted.json"
                    require(rec["choice"]==read(choice)["answer"], "goal mismatch")
                    evidence[str(choice)] = sha(choice)
        route = read(DIR/f"decisions/{kind}3.json")["selection"]["route"]
        require(set(route)==set(CELLS) and set(route.values()) <= {"v1","v2","v3"}, "invalid deployment")
        plans[kind+"_route"] = {g:sha(controller(kind,int(v[-1]))) for g,v in route.items()}
        plans[kind+"_latest"] = dict.fromkeys(CELLS,sha(controller(kind,3)))
    seen, unique = {}, {}
    for label, assignment in plans.items():
        sig = digest(assignment)
        unique[label] = seen.setdefault(sig,label)
    for file in [Path(__file__),Path(__file__).with_name("measure.py"),DIR/"protocol.json"]:
        evidence[str(file)] = sha(file)
    return dict(plans=plans,weights=weights,evidence=evidence,source=unique,
                primary=PRIMARY,test_panel=read(DIR/"protocol.json")["panels"]["test"])


def freeze():
    verify()
    require(not LOCK.exists() and not (DIR/"blind").exists(),"existing test")
    record = policies()
    record = json.loads(json.dumps(record))
    with LOCK.open("x") as f:
        json.dump(record,f,indent=2,sort_keys=True)
    print("frozen",record["source"],sha(LOCK),flush=True)


class Runner:
    """Select exactly once from public initial observations, then use the original controller."""
    def __init__(self,assignment,models,n):
        self.assignment = assignment
        self.runners = {k:V52CoordinatorRunner(plan("none"),{},models[k],n,CPU) for k in set(assignment.values())}
        self.which, self.opening = {}, {}

    def reset_envs(self,env_indices,obs_batch,avail_batch):
        for j,i in enumerate(env_indices):
            o,a = obs_batch[j],avail_batch[j]
            label = classify_opening_regime(extract_public_step_info(o,a,"protoss"))
            g = cell(label["spawn_layout"],label["melee_count"])
            k = self.assignment[g]
            self.which[i],self.opening[i] = k,g
            self.runners[k].reset_envs([i],o[None],a[None])

    def act(self,obs_batch,avail_batch,env_indices,deterministic=True):
        require(deterministic,"stochastic test")
        out = np.empty(obs_batch.shape[:2],dtype=np.int64)
        for k,runner in self.runners.items():
            js = [j for j,i in enumerate(env_indices) if self.which[i]==k]
            if js:
                out[js] = runner.act(obs_batch[js],avail_batch[js],[env_indices[j] for j in js],True)
        return out

    def on_terminal(self,i,obs,avail=None):
        self.runners[self.which[i]].on_terminal(i,obs,avail)

    def get_env_telemetry(self,i):
        k = self.which[i]
        return dict(self.runners[k].get_env_telemetry(i),selected_sha256=k,opening_cell=self.opening[i])


def locked():
    verify()
    record = read(LOCK)
    require(digest(record)==digest(policies()),"post-freeze change")
    p = validate_panel(read(DIR/"panels/test.json"))
    require(p["sha256"]==record["test_panel"],"test drift")
    return record,p


def run_test(kind,workers):
    record, p = locked()
    labels = [k for k,v in record["source"].items() if k==v and k.startswith(kind+"_")]
    if not labels:
        return
    out = DIR/"blind"
    out.mkdir(exist_ok=True)
    require(all(not (out/f"{k}.json").exists() for k in labels),"no re-evaluation")
    models = {k:load(path) for k,path in record["weights"].items()}
    vec = LedgerEnv(workers,DIR/f"native_test_{kind}",15290000)
    try:
        for k in labels:
            runner = Runner(record["plans"][k],models,workers)
            d = vec.evaluate_panel(p,runner,column="test_eval")
            assert_paired(d,d)
            require(d["panel_sha256"]==p["sha256"] and len(d["episodes"])==p["n_episodes"],"incomplete")
            d["lock_sha256"] = sha(LOCK)
            save_json(out/f"{k}.json",d)
            print("complete",k,len(d["episodes"]),flush=True)
    finally:
        vec.close()


def analyze():
    record,p = locked()
    data = {k:read(DIR/f"blind/{v}.json") for k,v in record["source"].items()}
    known, mismatches = {}, []
    for k,d in data.items():
        assert_paired(data["fixed_latest"],d)
        require(d["lock_sha256"]==sha(LOCK) and d["panel_sha256"]==p["sha256"],"wrong freeze")
        require(len(d["episodes"])==len(p["cases"])==300,"length")
        require(d["outcomes"]==[int(e["won"]) for e in d["episodes"]] and sum(d["outcomes"])==d["wins"],"outcome")
        for e,c in zip(d["episodes"],p["cases"]):
            require(e["case_id"]==c["case_id"] and e["seed"]==c["seed"],"wrong case")
            t = e["planner_telemetry"]
            m = record["plans"][k][key(e)]
            require(t["selected_sha256"]==m and t["opening_cell"]==key(e) and not t["regroup_triggered"],"route")
            u = (c["case_id"],m)
            trace = (e["won"],t["actions_sha256"])
            if known.setdefault(u,trace)!=trace:
                mismatches.append([k,c["case_id"]])
    tests = {x+"_vs_"+y:paired(data[x],data[y]) for x,y in [
        *PRIMARY,("guided_latest","fixed_latest"),("fixed_route","fixed_latest"),("guided_route","fixed_latest")]}
    for k,q in holm({x+"_vs_"+y:tests[x+"_vs_"+y]["p"] for x,y in PRIMARY}).items():
        tests[k]["holm_2"] = q
    w = {k:np.array(d["outcomes"],dtype=int) for k,d in data.items()}
    rows = [key(e) for e in data["fixed_latest"]["episodes"]]
    groups = {}
    for g in ("all",*CELLS,"spread","compact"):
        mask = np.array([g=="all" or x==g or x.startswith(g+"_") for x in rows])
        if mask.any():
            groups[g] = dict(n=int(mask.sum()),wins={k:int(y[mask].sum()) for k,y in w.items()},
                             interaction=effect((w["guided_route"]-w["guided_latest"]-w["fixed_route"]+w["fixed_latest"])[mask]))
    changes = {}
    for kind in KINDS:
        x,y = (data[kind+"_"+z]["episodes"] for z in ("route","latest"))
        changes[kind] = dict(reassigned=sum(a["planner_telemetry"]["selected_sha256"]!=b["planner_telemetry"]["selected_sha256"]
                                            for a,b in zip(x,y)),
                            actions_changed=sum(a["planner_telemetry"]["actions_sha256"]!=b["planner_telemetry"]["actions_sha256"]
                                                for a,b in zip(x,y)))
    summary = dict(groups=groups,tests=tests,lock_sha256=sha(LOCK),source=record["source"],changes=changes,
                   physical_test_steps=sum(data[k]["steps"]["test_eval"] for k in set(record["source"].values())),
                   inconsistent_same_model=mismatches)
    save_json(DIR/"results.json",summary)
    print(json.dumps(summary,indent=2),flush=True)
    require(not mismatches,"identical-policy mismatch, review before attribution")


if __name__=="__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("stage",choices=["continue","freeze","fixed","guided","report"])
    ap.add_argument("--workers",type=int,default=16)
    ap.add_argument("--device",default="cuda")
    a = ap.parse_args()
    torch.set_num_threads(1)
    if a.stage=="continue":
        continue_training(torch.device(a.device))
    elif a.stage=="freeze":
        freeze()
    elif a.stage=="report":
        analyze()
    else:
        run_test(a.stage,a.workers)
