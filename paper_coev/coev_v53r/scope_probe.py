"""Exploratory recomposition of whole episodes. No simulated or inferred outcomes."""
from .study import DIR, CELLS, read, save_json, sha, checkpoint, require, old, library
from .audit import REV, compare, check_plan, assert_paired
from .round6 import OUT

def main():
    contract=read(DIR/"calls/contract_r7/accepted.json")["answer"]
    target=contract["domain"]
    require(target in CELLS and contract["init_from"]=="v6","expected a single target with v6 parent")
    rows={key:read(DIR/"blind"/(key+".json")) for key in
          ("guided_latest","guided_route","fixed_route","fixed_latest","original_full")}
    remainder=read(OUT/"guided_r6_remaining.json")
    v6=dict(zip(remainder["indices"],remainder["episodes"],strict=True))
    rows["guided_r6"]=dict(episodes=[v6.get(i,e) for i,e in enumerate(rows["guided_route"]["episodes"])])
    check_plan(rows["guided_r6"],dict.fromkeys(CELLS,sha(checkpoint("guided",6))),{})
    for x in rows.values():
        assert_paired(x,rows["guided_latest"])
    route={g:("v7" if g==target else "v6") for g in CELLS}
    test=[e if old.ep_cell(e)==target else rows["guided_r6"]["episodes"][i]
          for i,e in enumerate(rows["guided_latest"]["episodes"])]
    check_plan(dict(episodes=test),{g:sha(checkpoint("guided",int(ver[1:]))) for g,ver in route.items()},{})
    outcomes=[int(e["won"]) for e in test]
    dev=library("guided",7)
    dev_wins=sum(dev[route[old.ep_cell(e)]]["outcomes"][i] for i,e in enumerate(dev["v6"]["episodes"]))
    report=dict(status="POST HOC ONLY. Chosen after observing test performance. Do not add to confirmatory results.",
                target=target,route=route,dev_200=dev_wins,wins=sum(outcomes),n=len(test),
                comparisons={k:compare(outcomes,[int(e["won"]) for e in d["episodes"]]) for k,d in rows.items()})
    save_json(REV/"scope_probe.json",report)
    print(dev_wins,report["wins"],report["comparisons"]["fixed_route"],report["comparisons"]["guided_route"])


if __name__=="__main__":
    main()
