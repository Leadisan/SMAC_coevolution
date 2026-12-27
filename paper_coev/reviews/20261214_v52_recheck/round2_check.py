"""Post-main independent same-stage diagnosis. One predeclared all-case contrast."""
import argparse
import json
from audit import ROOT
import torch
from paper_coev.coev_v5.ledger_env import LedgerEnv
from paper_coev.coev_v5.protocol_v5 import Exclusions, sha
from paper_coev.coev_v52b.common import RUNS, evaluate, fresh_panel, load, paired, read, require
from paper_coev.coev_v52b.finish import LOCK, locked
from paper_coev.coev_v52b.measure import check_receipt
from paper_coev.coev_v52b.stats import compare
from paper_coev.coev_v52b.study import C1
from paper_coev.protocol import save_json
from pathlib import Path

OUT = RUNS/"v52r_stage2_check_1530"


def main():
    arg = argparse.ArgumentParser(description=__doc__)
    arg.add_argument("--execute",action="store_true")
    args = arg.parse_args()
    torch.set_num_threads(1)
    locked()
    require(not OUT.exists(), "do not repeat this study")
    ex = Exclusions.historical()
    p = fresh_panel(ex,"v52r_same_round2_300",15300000,300)
    models = {}
    sources = {}
    for k in ("fixed","guided"):
        f = check_receipt(k,2)
        meta = read(f.parent/"train_log.json")["meta"]
        require(meta["seed"]==14003231 and meta["env_steps_trained"]==137216 and
                Path(meta["init_ckpt"])==C1 and Path(meta["ref_ckpt"])==C1, "R2 mismatched lineage")
        models[k] = load(f)
        sources[k] = dict(weight=sha(f),seed=meta["seed"],steps=meta["env_steps_trained"])
    plan = dict(program=sha(Path(__file__)),stage="Designed after seeing V52R, independent diagnostic panel.",
                main_lock=sha(LOCK),panel=p["sha256"],history=ex.files,sources=sources,
                per_policy_budget=122312+137216,parent=sha(C1),decision="deploy each R2 directly in every case",
                primary="guided R2 minus general R2 on all 300. Two-sided exact paired McNemar. No plan selection.",
                secondary="compact/spread exploratory diagnostics. Never pool with main panel.")
    print("Ready",p["sha256"],sources,flush=True)
    if not args.execute:
        return
    OUT.mkdir(exist_ok=False)
    save_json(OUT/"panels/r2.json",p)
    save_json(OUT/"protocol.json",plan)
    ev = {}
    vec = LedgerEnv(40,OUT/"native",15350000)
    try:
        for k in ("fixed","guided"):
            ev[k] = evaluate(vec,p,models[k],{},"none",column="test_eval")
            save_json(OUT/f"{k}.json",ev[k])
            print("complete",k,len(ev[k]["episodes"]),flush=True)
        steps = vec.counts()
    finally:
        vec.close()
    a,b = ev["guided"],ev["fixed"]
    require(steps["test_eval"]==sum(e["ep_len"] for t in ev.values() for e in t["episodes"])==sum(steps.values()),"steps")
    results = dict(all=paired(a,b),wins={k:t["wins"] for k,t in ev.items()},steps=steps)
    for layout in ["compact","spread"]:
        require([e["opening_regime"] for e in a["episodes"]]==[e["opening_regime"] for e in b["episodes"]],"layout")
        w = {k:[r["won"] for r in t["episodes"] if r["opening_regime"]["spawn_layout"]==layout] for k,t in ev.items()}
        results[layout] = dict(wins={k:sum(x) for k,x in w.items()},comparison=compare(w["guided"],w["fixed"]))
    save_json(OUT/"results.json",results)
    print(json.dumps(results))


if __name__=="__main__":
    main()
