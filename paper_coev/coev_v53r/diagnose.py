"""Exploratory tests on sealed snapshots. No checkpoint selection."""
import numpy as np
from .audit import P, REV, read, check, v, save_json
from paper_coev.coev_v52b.stats import compare, effect, holm
from paper_coev.protocol import assert_paired


def main():
    lock=v._load_locked()
    inventory=v.Exclusions()
    blocks={}
    names=("guided_r7_route","guided_r7_latest","fixed_r7_route","fixed_r7_latest","heuristic_r7_route")
    for folder in sorted((P/"blind").iterdir()):
        panel=read(P/"panels"/(folder.name+".json"))
        for row in panel["cases"]:
            inventory.add(row)
        def load(name):
            return read(folder/(lock["source"][name]+".json"))
        ref=load(names[0])
        def vals(name):
            d=load(name)
            assert_paired(ref,d)
            return np.asarray(d["outcomes"],int)
        blocks[folder.name]={k:vals(k) for k in names}
        if folder.name=="blind_300":
            f0,g0,f1,g1=map(vals,["fixed_r3_latest","guided_r3_route","fixed_r7_latest","guided_r7_route"])
            stages={}
            for g in ("all","compact","spread"):
                mask=np.array([g=="all" or v.ep_cell(e).startswith(g) for e in ref["episodes"]])
                stages[g]=dict(n=int(mask.sum()),wins=[int(x[mask].sum()) for x in (f0,f1,g0,g1)],
                    fixed=compare(f1[mask],f0[mask]),full=compare(g1[mask],g0[mask]),
                    relative_growth=effect(((g1-g0)-(f1-f0))[mask],True))
    out=dict(scope="post hoc, conditional on one set of weights; no change to primary tests",
             order="fixed R3, fixed R7, guided R3, guided R7",stages=stages,panels=list(blocks))
    # Same cases within each panel. Keep all 4 panels and both favorable and unfavorable contrasts.
    pooled={k:np.concatenate([rows[k] for rows in blocks.values()]) for k in names}
    comps={k:compare(pooled[names[0]],pooled[k]) for k in names[1:]}
    adj=holm({k:z["p"] for k,z in comps.items()})
    for k,stats in comps.items():
        stats["holm_four_pooled"]=adj[k]
        stats["wins_in_panel_order"]=[int(row[k].sum()) for row in blocks.values()]
        stats["equal_task_mean_pp"]=round(float(np.mean([np.mean(row[names[0]]-row[k]) for row in blocks.values()]))*100,4)
    out["exploratory_750"]=dict(total_wins={k:int(val.sum()) for k,val in pooled.items()},paired=comps,
        weighting="Episode-weighted, 40% original 5v5 and 20% each transfer panel. Also report an equal-panel point estimate.")
    separate={suite+"/"+k:compare(row[names[0]],row[k])["p"] for suite,row in blocks.items() for k in names[1:]}
    out["holm_16_separate"]=holm(separate)
    check(len(inventory.configs)==750,"duplicate openings")
    save_json(REV/"diagnostics.json",out)
    for k,r in stages.items():
        print(k,r["wins"],r["relative_growth"])
    print(out["exploratory_750"]["total_wins"])
    for k,r in comps.items():
        print(k,r["pp"],r["paired_ci95_pp"],round(r["holm_four_pooled"],5),r["equal_task_mean_pp"])


if __name__=="__main__":
    main()
