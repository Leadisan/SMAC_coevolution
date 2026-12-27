"""Compare unchanged, hash-matched policies across both 5v5 panels. Exploratory only."""
import numpy as np
from .audit import v, P, REV, read, save_json, validate, check, check_plan, compare, holm
from .study import DIR


def main():
    old=read(P/"test_lock.json")
    new=read(DIR/"test_lock.json")
    pairs={"G":("guided_r7_route","original_full"),"F7":("fixed_r7_latest","fixed_latest"),
           "F6":("fixed_r7_global_best","fixed_route")}
    inventory=v.Exclusions()
    tables=[]
    for root,folder,name,i in ((P,P/"blind/blind_300","blind_300",0),(DIR,DIR/"blind","test_300",1)):
        panel=read(root/f"panels/{name}.json")
        for c in panel["cases"]:
            inventory.add(c)
        raw={}
        for k,both in pairs.items():
            check(old["plans"][both[0]]==new["plans"][both[1]],"weight change")
            label=both[i]
            source=old["source"][label] if i==0 else label
            d=read(folder/(source+".json"))
            validate(d,panel,raw.get("G"))
            check_plan(d,old["plans"][both[0]],{})
            raw[k]=d
        tables.append((np.array([v.ep_cell(e) for e in raw["G"]["episodes"]]),
                       {k:np.array(rec["outcomes"],int) for k,rec in raw.items()}))
    check(len(inventory.configs)==600,"duplicate cases")
    tables.append((np.concatenate([z[0] for z in tables]),
                   {k:np.concatenate([z[1][k] for z in tables]) for k in pairs}))
    out={"scope":"Descriptive replication and post-hoc pooling, identical controller assignments only. G is original V5.3, never V5.3R."}
    for title,(labels,w) in zip(("old","new","pooled"),tables):
        rows={}
        for g in ("all","compact","spread",*v.CELLS):
            mask=np.array([g=="all" or v0.startswith(g) for v0 in labels])
            rows[g]=dict(n=int(mask.sum()),wins={k:int(y[mask].sum()) for k,y in w.items()},
                         original_vs_fixed=compare(w["G"][mask],w["F7"][mask]))
        adj=holm({g:rows[g]["original_vs_fixed"]["p"] for g in v.CELLS})
        out[title]=dict(groups=rows,holm_within_four=adj,fixed6_vs_7=compare(w["F6"],w["F7"]))
    results=read(DIR/"results.json")
    out["repair_subgroups_holm"]=holm({g:results["groups"][g]["full_vs_fixed"]["p"] for g in v.CELLS})
    save_json(REV/"replication.json",out)
    for name in ("old","new","pooled"):
        print(name,out[name]["groups"]["all"]["wins"],"fixed v6-v7",out[name]["fixed6_vs_7"]["p"])
        for g in v.CELLS:
            rec=out[name]["groups"][g]
            print(g,rec["n"],rec["wins"],round(rec["original_vs_fixed"]["pp"],2),round(out[name]["holm_within_four"][g],5))


if __name__=="__main__":
    main()
