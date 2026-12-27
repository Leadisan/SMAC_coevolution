"""Offline reconstruction of the V5.3 results. No model inference or weight updates."""
from collections import Counter
from pathlib import Path
import numpy as np
from paper_coev.coev_v53 import study_v53 as v
from paper_coev.coev_v5.ledger_env import read_journal
from paper_coev.coev_v52b.stats import compare, effect, holm
from paper_coev.protocol import assert_paired, save_json, validate_panel

REV = v.ROOT/"paper_coev/reviews/20261215_v53_recheck"
P = v.DIR
read, sha, check = v.read, v.sha, v.require


def ledger(path):
    logs = list(path.glob("worker_*.steps"))
    check(bool(logs),f"missing ledger {path}")
    return sum((read_journal(p) for p in logs),Counter())


def validate(d, panel, ref=None):
    assert_paired(d,ref if ref is not None else d)
    e = d["episodes"]
    check(d["panel_sha256"] == panel["sha256"], "panel hash mismatch")
    check(len(e) == len(panel["cases"]) == d["n"],"missing episodes")
    check([int(a["won"]) for a in e] == d["outcomes"] and sum(d["outcomes"]) == d["wins"], "wins")
    for a, c in zip(e,panel["cases"]):
        check((a["case_id"], a["seed"]) == (c["case_id"],c["seed"]), "case order")
        rc = c["reset_config"]
        team = rc["team_gen"]["ally_team"]
        sp = dict(ally_team=team,ally_start_positions=rc["ally_start_positions"]["item"])
        check(v.spec_matches_domain(sp,v.ep_cell(a)), "cell mismatch")
        check(a["opening_regime"]["melee_count"] == team.count("zealot"), "melee count")
        check(a["opening_regime"]["rare_count"] == team.count("colossus"), "rare count")
    if "steps" in d:
        check(sum(d["steps"].values()) == sum(a["ep_len"] for a in e), "native lengths")


def check_plan(d,plan,seen):
    for a in d["episodes"]:
        g = v.ep_cell(a)
        t = a["planner_telemetry"]
        check(t["opening_cell"] == g and plan[g] == t["selected_sha256"],"misrouted controller")
        key = (a["case_id"],plan[g])
        trace = (a["initial_state_hash"],a["ep_len"],a["won"],t["actions_sha256"])
        check(seen.setdefault(key,trace) == trace, "same controller executed differently")


def group_stats(episodes,y,full="guided_route",fixed="fixed_latest"):
    groups = [v.ep_cell(e) for e in episodes]
    masks = {"all":np.ones(len(episodes),dtype=bool)}
    for g in [*v.CELLS,"compact","spread"]:
        masks[g] = np.array([x.startswith(g) for x in groups])
    result = {}
    for g, mask in masks.items():
        w = {k:z[mask] for k,z in y.items()}
        if not mask.any():
            continue
        result[g] = dict(n=int(mask.sum()),wins={k:int(z.sum()) for k,z in w.items()},
            full_vs_fixed=compare(w[full],w[fixed]),
            routing_guided=compare(w[full],w["guided_latest"]),
            routing_fixed=compare(w["fixed_route"],w[fixed]),
            interaction=effect(w[full]-w["guided_latest"]-w["fixed_route"]+w[fixed],True))
    return result


def main():
    lock = v._load_locked()
    lock_hash = sha(P/"test_lock.json")
    prior = read(P/"v53_results.json")
    check(prior["lock_sha256"]==lock_hash,"test lock")
    out = dict(lock=lock_hash,train={},dev={},tests={},panels={})
    shared = read(REV.parent/"20261214_v52_recheck/audit.json")["budget"]["phases"][0]
    check(sum(shared.values()) == v.SHARED_C1_STEPS, "shared count")
    check(shared["demo"]==read(v.BC_CKPT.parent/"bc_log.json")["demo_steps"], "demo")
    out["shared"] = shared
    dev = validate_panel(read(P/"panels/dev_200.json"))
    dev_steps = 0
    for arm in v.ARMS:
        d = v.load_dev_library(arm,7)
        card = v.build_capability_card(d)
        out["dev"][arm] = {g:dict(n=b["n"],wins={k:c["wins"] for k,c in b["controllers"].items()})
                            for g,b in card["by_group"].items()}
        paths = {"v1":[1]}
        rounds = {}
        for r in range(1,8):
            x = d[f"v{r}"]
            validate(x,dev,d["v1"])
            if r>1 or arm=="fixed":
                prefix = f"{arm}_r{r}" if r>1 else "common_r1"
                count = ledger(P/f"native_dev_{prefix}")
                check(count==Counter(dev_eval=x["steps"]["dev_eval"]),"dev ledger")
                dev_steps += count["dev_eval"]
            if r==1:
                continue
            path = v.controller_path(arm,r)
            rec = read(path.parent/"receipt.json")
            ch = rec["choice"]
            check(read(P/f"decisions/contract_{arm}_r{r}.json")==ch,"choice")
            check(rec["init_from"]==ch["init_from"] and rec["init_from"] in paths,"parent")
            check(rec["init_sha"]==sha(v.controller_path(arm,int(ch["init_from"][1:]))),"init hash")
            check(rec["seed"]==v.ROUNDS[r]["seed"] and rec["final"]==sha(path),"training model")
            native = ledger(P/f"native_train_{arm}_r{r}")
            check(native==Counter(rec["ledger"])==Counter(combat=v.ROUND_STEPS),"train ledger")
            paths[f"v{r}"] = paths[ch["init_from"]]+[r]
            rounds[r]=dict(from_version=ch["init_from"],domain=ch["domain"],focused_workers=ch["focused_workers"],
                           in_domain=rec["in_domain_episodes"],sampled=rec["sampled_episodes"],native=dict(native))
        final = read(P/f"decisions/route_{arm}_r7.json")
        route = final["selection"]["route"]
        selected = sorted({r for ver in route.values() for r in paths[ver]})
        routed = sum(d[route[v.ep_cell(e)]]["outcomes"][i] for i,e in enumerate(d["v1"]["episodes"]))
        check(routed==final["dev_routed_wins"],"dev outcome reconstruction")
        out["train"][arm]=dict(rounds=rounds,paths=paths,route=route,dev_routed=routed,
            all_steps=sum(shared.values())+sum(z["native"]["combat"] for z in rounds.values()),
            deployed_ancestors=selected,other_rounds=sorted(set(range(1,8))-set(selected)))
    check(dev_steps == prior["dev_eval_steps_total"],"dev total")
    out["dev_steps"]=dev_steps
    total=0
    for folder in sorted((P/"blind").iterdir()):
        k = folder.name
        panel = validate_panel(read(P/"panels"/(k+".json")))
        datasets = {f.stem:read(f) for f in folder.glob("*.json")}
        ref = datasets["guided_r7_route"]
        seen = {}
        for name,data in datasets.items():
            validate(data,panel,ref)
            check(data["lock_sha256"] == lock_hash,"plan hash")
            if name!="llm_only_dsl":
                check_plan(data,lock["plans"][name],seen)
            if k!="blind_6v6_150":
                total += data["steps"]["test_eval"]
        y = {name:np.array(datasets[src]["outcomes"],dtype=int) for name,src in lock["source"].items() if src in datasets}
        y["llm_only_dsl"] = np.array(datasets["llm_only_dsl"]["outcomes"])
        groups = group_stats(ref["episodes"],{name.replace("_r7_","_"):z for name,z in y.items()})
        stats = {name:compare(y["guided_r7_route"],z) for name,z in y.items()}
        out["panels"][k]=dict(groups=groups,full_vs=stats,n_distinct_case_weights=len(seen),files=len(datasets))
        if k=="blind_300":
            mult=holm({b:stats[b]["p"] for a,b in v.PRIMARY_TESTS_R7})
            out["tests"]={b:dict(**stats[b],holm=mult[b]) for a,b in v.PRIMARY_TESTS_R7}
            for a,b in v.PRIMARY_TESTS_R7:
                check(stats[b]["p"] == prior["tests"][a+"_vs_"+b]["p"],"paired statistics")
            out["supplementary"]={a+"_vs_"+b:compare(y[a],y[b]) for a,b in [
                ("fixed_r7_route","fixed_r7_latest"),("guided_r7_latest","fixed_r7_latest"),
                ("guided_r7_route","guided_r3_route"),("fixed_r7_latest","fixed_r3_latest")]}
            out["cell_holm"]=holm({g:groups[g]["full_vs_fixed"]["p"] for g in v.CELLS})
    check(total==prior["blind_eval_5v5_steps_total"]==ledger(P/"native_blind_5v5_00")["test_eval"],"blind steps")
    out["test_5v5_steps"]=total
    save_json(REV/"audit.json",out)
    print("V5.3 audit passed",lock_hash,dev_steps,total)
    for k,table in out["panels"].items():
        row=table["groups"]["all"]
        print(k,{key:row["wins"][key] for key in ["guided_route","guided_latest","fixed_route","fixed_latest","heuristic_route"]})
    print("Holm", {k:round(r["holm"],5) for k,r in out["tests"].items()})


if __name__=="__main__":
    main()
