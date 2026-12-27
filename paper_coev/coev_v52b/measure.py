"""Development measurement of the retained skill library for V52R."""
import argparse
import numpy as np
import torch

from paper_coev.coev_v5.ledger_env import LedgerEnv
from paper_coev.coev_v5.protocol_v5 import sha
from paper_coev.protocol import assert_paired, save_json
from .common import evaluate, load, read, require
from .study import CELLS, DIR, ask, cell, controller, obj, verify


def key(e):
    o = e["opening_regime"]
    return cell(o["spawn_layout"],o["melee_count"])


def key_path(kind,r):
    return DIR/"dev"/("common1.json" if r==1 else f"{kind}{r}.json")


def check_receipt(kind,r):
    path = controller(kind,r)
    if r>1 and kind=="guided":
        rec = read(path.parent/"receipt.json")
        require(rec["final"]==sha(path) and rec["init"]==sha(controller(kind,r-1)),"checkpoint drift")
    return path


def measure(kind,rounds,workers=16):
    verify()
    require(not (DIR/"test_lock.json").exists(),"test already locked")
    p = read(DIR/"panels/measure.json")
    for r in rounds:
        check_receipt(kind,r)
    folder = DIR/f"native_dev_{kind}_{''.join(map(str,rounds))}"
    vec = LedgerEnv(workers,folder,15220000)
    try:
        for r in rounds:
            out = key_path(kind,r)
            require(not out.exists(),"do not repeat development rollouts")
            path = check_receipt(kind,r)
            data = evaluate(vec,p,load(path),{},"none")
            data["model_sha256"] = sha(path)
            if r>1:
                assert_paired(read(key_path(kind,1)),data)
            save_json(out,data)
            print("measure",kind,r,data["wins"],"/100",flush=True)
        save_json(folder/"steps.json",vec.counts())
    finally:
        vec.close()


def describe(d,route=None):
    latest = "v"+str(len(d))
    layout = [key(e) for e in d["v1"]["episodes"]]
    w = {k:np.asarray(r["outcomes"],dtype=int) for k,r in d.items()}
    if route is not None:
        w["deployed"] = np.array([w[route[k]][i] for i,k in enumerate(layout)])
    stats = {}
    for g in (*CELLS,"all"):
        mask = np.array([g=="all" or k==g for k in layout])
        stats[g] = dict(n=int(mask.sum()),controllers={})
        for k,y in w.items():
            diff = (y-w[latest])[mask]
            stats[g]["controllers"][k] = dict(wins=int(y[mask].sum()),saved_vs_latest=int((diff>0).sum()),
                                                lost_vs_latest=int((diff<0).sum()))
    return stats


def route_for(kind,r):
    verify()
    require(not (DIR/"test_lock.json").exists(),"already locked")
    d = {}
    for i in range(1,r+1):
        data = read(key_path(kind,i))
        require(data["model_sha256"]==sha(check_receipt(kind,i)), "development model mismatch")
        require(data["panel_sha256"]==read(DIR/"protocol.json")["panels"]["measure"],"development panel mismatch")
        if d:
            assert_paired(d["v1"],data)
        d[f"v{i}"] = data
    stats = describe(d)
    prompt = (
        "You direct a cooperative team in the SMACv2 simulator. Select exactly one retained controller per public "
        "opening group to maximize complete game wins on independent games from the same distribution. "
        "Use only the development measurements. All controllers were evaluated on the same cases. "
        "v1 is the original controller. Higher indices indicate later training, not necessarily higher ability. "
        "Regroup remains off. Balanced includes 0-2 zealots, melee means 3-5, spread means max initial "
        "ally distance above 5. Account for sampling uncertainty and avoid fitting small cells. "
        "Give the route and justify where a skill changes the team plan. Output JSON only. No tools, "
        "commands, history, web or files.\n"+json_dump(stats))
    schema = obj(dict(rationale=dict(type="string",minLength=5),
                      route=obj({g:dict(type="string",enum=list(d)) for g in CELLS})))
    ans = ask(f"p_{kind}{r}",prompt,schema)
    state = dict(selection=ans,by_opening=describe(d,ans["route"]))
    save_json(DIR/f"decisions/{kind}{r}.json",state)
    print("route",kind,r,ans["route"],flush=True)
    return state


def json_dump(data):
    import json
    return json.dumps(data,sort_keys=True)


if __name__=="__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--fixed",action="store_true")
    ap.add_argument("--workers",type=int,default=16)
    args = ap.parse_args()
    torch.set_num_threads(1)
    if args.fixed:
        measure("fixed",[1,2,3],args.workers)
        for r in (2,3):
            route_for("fixed",r)
