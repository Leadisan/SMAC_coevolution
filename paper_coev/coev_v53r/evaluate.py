"""One locked follow-up panel. A controller is deterministic after selection at step zero."""
import argparse
from copy import deepcopy
from pathlib import Path
from collections import Counter
import torch
import numpy as np
from paper_coev.vec_env import aggregate_eval_results
from paper_coev.coev_v52b.stats import compare, holm
from . import study as s
from .audit import validate, check_plan, ledger, group_stats
from .study import (DIR, PROTOCOL, CELLS, old, read, sha, digest, save_json,
                    require, assert_paired, validate_panel, LedgerEnv)

LOCK = DIR/"test_lock.json"
ORDER = ("guided_route","fixed_latest","guided_latest","fixed_route","original_full")


def verify_calls():
    # Recompute the cached key without allowing any new requests in this phase.
    def accepted(name):
        root = DIR/"calls"/name
        record = read(root/"accepted.json")
        attempt = root/record["attempt"]
        req, meta = read(attempt/"request.json"),read(attempt/"result.json")
        require(record["model"]==meta["model_reported"]==req["model_requested"]==old.MODEL, "model")
        require(meta["status"]=="complete" and record["answer"]==read(attempt/"response.json"),"response")
        prompt = (attempt/"prompt.txt").read_text()
        schema = read(attempt/"schema.json")
        require(record["input"]==digest([prompt,schema,old.MODEL]),"prompt hash")
        old.Draft202012Validator(schema).validate(record["answer"])
        return record["answer"]
    prev = dict.fromkeys(CELLS,"v5")
    routes = {}
    for r in (6,7):
        c = accepted(f"contract_r{r}")
        path = s.checkpoint("guided",r)
        receipt = read(path.parent/"receipt.json")
        require(receipt["choice"]==c and c["init_from"]==f"v{r-1}","contract")
        require(receipt["init_sha"]==sha(s.checkpoint("guided",r-1)) and receipt["final"]==sha(path),"lineage")
        require(receipt["seed"]==s.ROUNDS[r]["seed"],"seed")
        require(ledger(DIR/f"native_train_r{r}")==Counter(receipt["ledger"])==Counter(combat=old.ROUND_STEPS),"PPO")
        data = s.library("guided",r)
        validate(data[f"v{r}"],read(old.DIR/"panels/dev_200.json"),data["v5"])
        require(ledger(DIR/f"native_dev_r{r}")==Counter(data[f"v{r}"]["steps"]),"dev steps")
        contract_prompt = DIR/"calls"/f"contract_r{r}"
        feedback = read(contract_prompt/"accepted.json")
        prompt = (contract_prompt/feedback["attempt"]/"prompt.txt").read_text()
        import json
        card = json.loads(prompt.splitlines()[-1])["feedback"]
        require(card["current_route"]==prev,"feedback route")
        require(card["by_group"]==old.build_capability_card(s.library("guided",r-1),prev)["by_group"],"feedback")
        prev = accepted(f"route_guided_r{r}")["route"]
    routes["guided_route"] = prev
    routes["fixed_route"] = accepted("route_fixed_r7")["route"]
    for arm in ("guided","fixed"):
        routes[arm+"_latest"]=dict.fromkeys(CELLS,"v7")
        for r in ((6,7) if arm=="guided" else (7,)):
            root = DIR/"calls"/f"route_{arm}_r{r}"
            p = (root/read(root/"accepted.json")["attempt"]/"prompt.txt").read_text()
            received = json.loads(p.splitlines()[-1])["measurements"]
            require(received==old.build_capability_card(s.library(arm,r),include_rare=False)["by_group"],"route data")
    return routes


def freeze():
    panel = s.prepare()
    old_lock = old._load_locked()
    routes = verify_calls()
    plans, weights, development = {},{},{}
    for key,route in routes.items():
        arm = key.split("_")[0]
        lib = s.library(arm,7)
        paths = {g:s.checkpoint(arm,int(ver[1:])) for g,ver in route.items()}
        plans[key] = {g:sha(p) for g,p in paths.items()}
        weights.update({sha(p):str(p) for p in paths.values()})
        development[key] = sum(lib[route[old.ep_cell(e)]]["outcomes"][i]
                                for i,e in enumerate(lib["v5"]["episodes"]))
    plans["original_full"] = old_lock["plans"]["guided_r7_route"]
    weights.update({h:old_lock["weights"][h] for h in plans["original_full"].values()})
    files = [Path(__file__),Path(__file__).with_name("audit.py"),DIR/"protocol.json",
             Path(old.compare.__code__.co_filename),*DIR.glob("calls/*/accepted.json"),
             *DIR.glob("dev/*.json"),*DIR.glob("guided/combat_r*/receipt.json"),
             *DIR.glob("guided/combat_r*/model_final.pt")]
    require(set(plans)==set(ORDER),"arms")
    record = dict(plans=plans, routes=routes,weights=weights,dev_wins=development,test=panel["sha256"],
                  order=list(ORDER),evidence={str(p):sha(p) for p in files},
                  primary=PROTOCOL["primary"],secondary="Old V5.3 guided R7 route as frozen replication comparator",
                  reuse="Only the same case and exact selected SHA on identical step-zero public opening; no splicing trajectories.")
    if not LOCK.exists():
        require(not (DIR/"blind").exists(),"partial evaluation before freeze")
        save_json(LOCK,record)
    require(read(LOCK)==record,"lock drift")
    return record,panel


def subset(panel, indices):
    rows = [panel["cases"][i] for i in indices]
    return validate_panel(dict(panel,cases=rows,n_episodes=len(rows),sha256=digest(rows)))


def missing(panel, plan, first, cache):
    if first is None:
        return list(range(len(panel["cases"])))
    return [i for i,e in enumerate(first["episodes"]) if (i,plan[old.ep_cell(e)]) not in cache]


def combine(panel, plan, first, cache):
    rows, sources = [],Counter()
    for i,ep in enumerate(first["episodes"]):
        raw, source = cache[i,plan[old.ep_cell(ep)]]
        e = deepcopy(raw)
        e["ep_idx"]=i
        rows.append(e)
        sources[source]+=1
    data = aggregate_eval_results(rows,panel)
    data.update(lock_sha256=sha(LOCK),sources=dict(sources))
    validate(data,panel,first)
    check_plan(data,plan,{})
    return data


def guard():
    # Leave the host free when the external training queue checks for an idle SC2 host.
    logs = old.DIR/"official_baselines/logs"
    if (logs/"eval_ood_spawn_150_mappo_1m.log").exists() and not (logs/"train_dmawm_405k.log").exists():
        raise RuntimeError("Yield to scheduled DMAWM startup; resume after the external job clears its resource gate.")


def run(workers, execute):
    record,panel = freeze()
    cache, seen, final = {},{},{}
    first, physical = None,0
    for name in ORDER:
        plan = record["plans"][name]
        indices = missing(panel,plan,first,cache)
        if indices:
            part = subset(panel,indices)
            out = DIR/"raw"/f"{name}.json"
            if not out.exists():
                require(execute,"still missing "+name)
                guard()
                models = {h:old.load_model(Path(record["weights"][h])) for h in set(plan.values())}
                print("Evaluating",name,"new episodes",len(indices),flush=True)
                native = DIR/f"native_test_{name}"
                require(not native.exists(),"partial run requires journal review "+name)
                n = min(workers,len(indices))
                vec = LedgerEnv(n,native,15490000+ORDER.index(name)*100)
                try:
                    runner = old.MultiSkillRouteRunner(plan,models,n)
                    result = vec.evaluate_panel(part,runner,column="test_eval")
                    result.update(lock_sha256=sha(LOCK),indices=indices)
                    save_json(out,result)
                finally:
                    vec.close()
            raw = read(out)
            require(raw["lock_sha256"]==sha(LOCK) and raw["indices"]==indices, "raw inputs")
            require(ledger(DIR/f"native_test_{name}")==Counter(raw["steps"]),"native test")
            validate(raw,part)
            check_plan(raw,plan,seen)
            if first is None:
                first = raw
            for i,row in zip(indices,raw["episodes"],strict=True):
                h = row["planner_telemetry"]["selected_sha256"]
                require((i,h) not in cache, "duplicate inference")
                cache[i,h]=(row,name)
            physical += raw["steps"]["test_eval"]
        d = combine(panel,plan,first,cache)
        target = DIR/"blind"/f"{name}.json"
        if execute and not target.exists():
            save_json(target,d)
        require(read(target)==d,"reconstructed deployment drift")
        final[name]=d
        print(name,"complete",d["n"],d["sources"],flush=True)
    y = {k:np.array(v["outcomes"],dtype=int) for k,v in final.items()}
    comps = {k:compare(y["guided_route"],v) for k,v in y.items() if k!="guided_route"}
    adjusted = holm({k:comps[k]["p"] for k in record["primary"]})
    for k,p in adjusted.items():
        comps[k]["holm"]=p
    ans = dict(lock_sha256=sha(LOCK),native_test_steps=physical,unique_episodes=len(cache),
               groups=group_stats(first["episodes"],y),full_vs=comps,
               supplemental=dict(latest=compare(y["guided_latest"],y["fixed_latest"]),
                                 original_vs_fixed=compare(y["original_full"],y["fixed_latest"])))
    if execute and not (DIR/"results.json").exists():
        save_json(DIR/"results.json",ans)
    require(read(DIR/"results.json")==ans,"report drift")
    print("Wins",ans["groups"]["all"]["wins"],"Tests",comps,flush=True)


if __name__=="__main__":
    p = argparse.ArgumentParser()
    p.add_argument("action",choices=["freeze","evaluate","audit"])
    p.add_argument("--workers",type=int,default=40)
    a = p.parse_args()
    torch.set_num_threads(1)
    if a.action=="freeze":
        lock,_ = freeze()
        print("Lock",sha(LOCK),lock["routes"],lock["dev_wins"])
    else:
        run(a.workers,a.action=="evaluate")
