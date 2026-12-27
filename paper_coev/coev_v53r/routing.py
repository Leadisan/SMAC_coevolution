"""Post-hoc diagnostics of the suggested p<.15 gate and the *observed* route alternatives."""
import numpy as np
from paper_coev.coev_v52b.stats import compare
from .audit import v, read, P, REV, save_json, assert_paired, check


def inspect(arm):
    lock=v._load_locked()
    lib=v.load_dev_library(arm,7)
    route=read(P/f"decisions/route_{arm}_r7.json")["selection"]["route"]
    keys={sha:tag for tag,d in lib.items() for sha in [d["model_sha256"]]}
    dev=lib["v7"]["episodes"]
    labels=[k for k in lock["plans"] if k.startswith(arm+"_") or k=="shared_r1"]
    folder=P/"blind/blind_300"
    latest=read(folder/(lock["source"][arm+"_r7_latest"]+".json"))
    full=read(folder/(lock["source"][arm+"_r7_route"]+".json"))
    assert_paired(latest,full)
    blinded=latest["episodes"]
    data={}
    for g in v.CELLS:
        dv=np.array([v.ep_cell(e)==g for e in dev])
        test=np.array([v.ep_cell(e)==g for e in blinded])
        def dy(k):
            return np.asarray(lib[k]["outcomes"],int)[dv]
        info=compare(dy(route[g]),dy("v7"))
        raw={}
        for name in labels:
            which=keys[lock["plans"][name][g]]
            rec=read(folder/(lock["source"][name]+".json"))
            assert_paired(latest,rec)
            w=np.asarray(rec["outcomes"],int)[test].tolist()
            check(raw.setdefault(which,w)==w,"inconsistent cached controller")
        wins={k:sum(w) for k,w in raw.items()}
        gate=route[g] if info["p"] < .15 and info["net"]>0 else "v7"
        data[g]=dict(route=route[g],dev=info,illustrative_gate=gate,gate_wins=wins[gate],
            n_blind=int(test.sum()),blind_by_version=wins,unmeasured=sorted(set(lib)-set(wins)),
            observed_max_wins=max(wins.values()),latest=wins["v7"],deployed=wins[route[g]])
    totals={k:sum(row[k] for row in data.values()) for k in ("latest","deployed","gate_wins","observed_max_wins")}
    check(totals["latest"]==latest["wins"] and totals["deployed"]==full["wins"],"wrong aggregate")
    return dict(**totals,cells=data)


if __name__=="__main__":
    report={a:inspect(a) for a in ("fixed","guided")}
    report["scope"]=("Post hoc only. Reconstruct the suggested unadjusted two-sided paired p<.15 plus positive dev net gain, "
        "limited to the original LLM choices vs v7. Observed maxima use test outcomes and cannot be deployed. "
        "No extrapolation to unmeasured version-cell pairs.")
    save_json(REV/"routing.json",report)
    for k in ("guided","fixed"):
        print(k,{a:b for a,b in report[k].items() if a!="cells"})
        for g,d in report[k]["cells"].items():
            print(g,d["route"],d["dev"]["saved"],d["dev"]["lost"],round(d["dev"]["p"],4),d["illustrative_gate"],d["blind_by_version"])
