from play import *
from audit import config, digest


def evaluate_all(s):
    stamp = sha(Z / "sealed.json")
    seal = read(Z / "sealed.json")
    assert seal["analysis"] == sha(Z / "analysis.sha256") and seal["deploy"] == digest(config())
    test = {"id": [panel(i) for i in range(IDFIRST, IDFIRST + TEST)], "ood": [panel(i) for i in range(SHIFT, SHIFT + OOD)]}
    assert digest(test) == seal["panels"]
    vec = StrictVec(N, base_seed=s * 100)
    try:
        for tag, plans in config().items():
            for a, settings in plans.items():
                k = settings["stage"]
                p = path(s) / (k + ".json")
                out = Z / "held" / str(s) / tag / (a + ".json")
                assert seal["stages"][f"{s}/{k}"] == sha(p)
                row = read(p)
                assert row["ck"] == sha(ck(s) if k == "base" else path(s) / (k + ".pt"))
                if out.exists():
                    assert read(out)["stamp"] == stamp
                    continue
                lib = [dict(x) for x in row["bank"]]
                tac = dict(
                    route=list(row["tactics"].get("route", [])),
                    revise_gate=list(row["tactics"].get("revise_gate", [])),
                    priority=list(row["tactics"].get("priority", [])),
                )
                if a in ("noT", "neither"):
                    tac = blank()
                if a in ("noD", "neither"):
                    n_init = len(read(path(s) / "init1.json")["bank"])
                    off_names = {v["name"] for v in lib[n_init:]}
                    tac["revise_gate"] = [x for x in tac["revise_gate"] if x["name"] not in off_names]
                    for v in lib[n_init:]:
                        v["gate"] = "0"
                first, n = (IDFIRST, TEST) if tag == "id" else (SHIFT, OOD)
                print("testing", tag, s, a, flush=True)
                eps = evaluate(vec, s, k, lib, tac, first, n, collect_profiles=False)
                save(out, dict(seed=s, variant=a, tag=tag, k=k, stamp=stamp, episodes=eps, bank=digest(lib), tactics=digest(tac)))
    finally:
        vec.close()


if __name__ == "__main__":
    evaluate_all(SEEDS[int(sys.argv[1])])
