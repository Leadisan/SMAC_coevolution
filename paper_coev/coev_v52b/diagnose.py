"""Nine frozen combinations, one fresh development panel. Default is CPU preflight."""
import argparse
import torch

from paper_coev.coev_v5.ledger_env import LedgerEnv
from paper_coev.coev_v5.protocol_v5 import Exclusions, sha
from paper_coev.protocol import save_json
from .common import RUNS, SHARED, V52, evaluate, fresh_panel, load, paired, require
from .stats import holm

# Use the same combat weights on each side of every routing contrast.
ARMS = {
    "F00": ("none", "rg_v1"),
    "F01": ("none", "rg_v1", "rg_v2"),
    "F10": ("none",),
    "F11": ("none", "rg_v1", "rg_v2"),
}
PRIMARY = [
    ("F00_none", "F00_rg_v1"), ("F01_none", "F01_rg_v1"),
    ("F01_rg_v2", "F01_rg_v1"), ("F11_rg_v2", "F11_none"),
]
EXTRA = [
    ("F10_none", "F00_none"), ("F11_none", "F01_none"),
    ("F11_none", "F10_none"), ("F11_rg_v2", "F11_rg_v1"),
    ("F01_rg_v2", "F01_none"), ("F11_none", "F01_rg_v2"),
    ("F10_none", "F00_rg_v1"), ("F11_none", "F01_rg_v1"),
]


def summarize(data):
    pairs = {a+"_vs_"+b:paired(data[a],data[b]) for a,b in PRIMARY+EXTRA}
    for k, p in holm({a+"_vs_"+b:pairs[a+"_vs_"+b]["p"] for a,b in PRIMARY}).items():
        pairs[k]["holm_4"] = p
    # With a fixed combat policy the option switch must leave all nontrigger
    # trajectories unchanged. Flag violations rather than drop those episodes.
    discrepancies = {}
    for branch, versions in ARMS.items():
        for v in versions[1:]:
            key = branch+"_"+v
            mismatches = []
            for x, y in zip(data[key]["episodes"],data[branch+"_none"]["episodes"]):
                t = x["planner_telemetry"]
                if not t["regroup_triggered"] and (
                        t["actions_sha256"] != y["planner_telemetry"]["actions_sha256"] or x["won"] != y["won"]):
                    mismatches.append(x["case_id"])
            discrepancies[key] = mismatches
    return dict(wins={k:r["wins"] for k,r in data.items()}, pairs=pairs,
                nontrigger_mismatches=discrepancies, clean_control=not any(discrepancies.values()))


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--execute",action="store_true")
    ap.add_argument("--workers",type=int,default=16)
    args = ap.parse_args()
    torch.set_num_threads(1)
    dest = RUNS / "v52b_frozen_diagnostic_1510"
    require(not dest.exists(), "diagnostic exists, refusing overwrite")
    inventory = Exclusions.historical()
    p = fresh_panel(inventory, "v52b_diagnostic_120",15100000,120)
    weights = {"rg_v1":SHARED/"rg_v1/model_final.pt"}
    for b, versions in ARMS.items():
        weights[b] = V52/f"branches/{b}/combat_r3/model_final.pt"
        if "rg_v2" in versions:
            weights[b+"_v2"] = V52/f"branches/{b}/rg_v2/model_final.pt"
    models = {k:load(path) for k,path in weights.items()}
    protocol = dict(panel=p["sha256"], history=inventory.files, arms=ARMS, primary=PRIMARY,
                    exploratory=EXTRA, workers=args.workers, n=120, episodes=1080,
                    weights={k:sha(path) for k,path in weights.items()})
    print("preflight OK",p["sha256"],len(models),"frozen weights",flush=True)
    if not args.execute:
        return
    dest.mkdir(exist_ok=False)
    save_json(dest/"panels/diagnostic.json",p)
    save_json(dest/"protocol.json",protocol)
    vec = LedgerEnv(args.workers,dest/"native",15120000)
    results = {}
    try:
        for b, versions in ARMS.items():
            lib = {"rg_v1":models["rg_v1"]}
            if "rg_v2" in versions:
                lib["rg_v2"] = models[b+"_v2"]
            for v in versions:
                key = b+"_"+v
                r = evaluate(vec,p,models[b],lib,v)
                save_json(dest/f"evals/{key}.json",r)
                results[key] = r
                print(key, r["wins"],"/120",flush=True)
        stats = summarize(results)
        stats["steps"] = vec.counts()
    finally:
        vec.close()
    save_json(dest/"diagnostic.json",stats)
    require(stats["clean_control"], "unexpected non-trigger changes, inspect diagnostic")


if __name__ == "__main__":
    main()
