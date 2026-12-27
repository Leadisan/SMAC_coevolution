"""Offline V5.2 verification. Run from any directory. No SC2, model or network."""
from collections import Counter
from itertools import groupby
from pathlib import Path
import csv
import hashlib
import json
import sys

import numpy as np

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
sys.path.insert(0, str(ROOT))
from paper_coev.protocol import assert_paired, digest, validate_panel
from paper_coev.coev_v52b.stats import compare, effect, holm

RUNS = ROOT / "paper_coev/runs"
RUN = RUNS / "bicoskill_v52_main_s1400"
ARMS = ("F11", "F11_ReplayEnd", "F00", "F10", "F01")
PRIMARY = ("F00", "F10", "F01", "F11_ReplayEnd")
MANIFEST = {}
PANELS = dict(dev_measure="v52_dev_measure", dev_select="v52_dev_select",
              blind_300="v52_blind_test_300", blind_6v6="v52_blind_6v6_150")


def check(cond, msg):
    if not cond:
        raise ValueError(msg)


def raw(p):
    b = p.read_bytes()
    MANIFEST[str(p.resolve().relative_to(ROOT))] = hashlib.sha256(b).hexdigest()
    return b


def read(p):
    return json.loads(raw(RUN / p))


def panels():
    hashes = read("sealed_hashes.json")
    seen, seeds, data = set(), set(), {}
    for name, stem in PANELS.items():
        p = validate_panel(read("panels/" + stem + ".json"))
        check(p["sha256"] == hashes[name] and len(p["cases"]) == p["n_episodes"], name)
        for c in p["cases"]:
            k = digest(c["reset_config"])
            check(k not in seen and c["seed"] not in seeds, f"reused reset or seed in {name}")
            seen.add(k)
            seeds.add(c["seed"])
        data[name] = p
    return data


def check_result(d, p, ref):
    assert_paired(ref, d)
    eps = d["episodes"]
    check(len(eps) == d["n"] == len(p["cases"]) and d["panel_sha256"] == p["sha256"], "panel metadata")
    check(len({e["initial_state_hash"] for e in eps}) == len(eps), "repeated initial state")
    w = [e["won"] for e in eps]
    check(set(w) <= {0, 1} and w == d["outcomes"] and sum(w) == d["wins"], "outcomes")
    check(abs(sum(w) / len(w) - d["win_rate"]) <= .000051, "win rate")
    for i, (e, c, f) in enumerate(zip(eps, p["cases"], ref["episodes"])):
        check(e["ep_idx"] == c["ep_idx"] == i and e["case_id"] == c["case_id"]
              and e["seed"] == c["seed"] and e["opening_regime"] == f["opening_regime"], f"case {i}")
    if "steps" in d:
        check(sum(e["ep_len"] for e in eps) == d["steps"]["test_eval"], "test step count")
    return np.array(w, dtype=int)


def panel_stats(prefix, p):
    arms = ("llm_only_dsl",) + (("llm_bc",) if prefix == "blind300" else ()) + ARMS
    ds = {k: read(f"blind_evals/{prefix}__{k}.json") for k in arms}
    w = {k: check_result(d, p, ds["F00"]) for k, d in ds.items()}
    eps = ds["F00"]["episodes"]
    spread = np.array([e["opening_regime"]["spawn_layout"] == "spread" for e in eps])
    trace = {a: [e["planner_telemetry"] for e in ds[a]["episodes"]] for a in ARMS}
    gate = np.array([t["regroup_triggered"] for t in trace["F00"]])
    check(not (gate & ~spread).any(), "unexpected compact trigger")
    for arm in ARMS:
        plan = read(f"branches/{arm}/final_plan.json")
        for t in trace[arm]:
            check(t["regroup_version"] == plan["regroup_version"], "plan mismatch")
    check([t["option_result"] for t in trace["F00"]] == [t["option_result"] for t in trace["F01"]],
          "different regroup outcomes between locked plans")
    group = dict(all=np.ones(len(eps), bool), compact=~spread, spread=spread,
                 original_trigger=gate, spread_outside=spread & ~gate)
    out = {}
    for name, mask in group.items():
        z = {a: v[mask] for a, v in w.items()}
        pairs = [("F11", a) for a in arms if a != "F11"] + [
            ("F10", "F00"), ("F01", "F00"), ("F10", "llm_only_dsl"), ("F11_ReplayEnd", "F01")]
        tests = {a + "_vs_" + b: compare(z[a], z[b]) for a, b in pairs}
        if name == "all":
            for k, val in holm({f"F11_vs_{a}": tests[f"F11_vs_{a}"]["p"] for a in PRIMARY}).items():
                tests[k]["holm_4" if prefix == "blind300" else "exploratory_holm_4"] = val
        out[name] = dict(n=int(mask.sum()), wins={k: int(v.sum()) for k, v in z.items()}, contrasts=tests,
                         interaction=effect(z["F11"] - z["F10"] - z["F01"] + z["F00"], True))
    out["option_terminations"] = {a: dict(Counter(t["option_result"]["reason"] for t in seq
                                                  if t["regroup_triggered"])) for a, seq in trace.items()}
    out["test_steps"] = sum(sum(e["ep_len"] for e in d["episodes"]) for d in ds.values())
    rows = [dict(panel=prefix, idx=i, case_id=e["case_id"], initial_state_hash=e["initial_state_hash"],
                 layout=e["opening_regime"]["spawn_layout"], F00_trigger=int(gate[i]),
                 reason=(trace["F00"][i]["option_result"] or {}).get("reason", ""),
                 **{a: int(v[i]) for a, v in w.items()}) for i, e in enumerate(eps)]
    return out, rows


def budget():
    # Execution order in this run, including F11's intermediate measurement.
    files = sorted((RUN / "native").glob("s_*/worker_*.steps"))
    check(len(files) == 16, "expected one 16-worker session")
    g = [Counter() for _ in range(25)]
    for p in files:
        def tags():
            for row in raw(p).splitlines():
                tag, ok = row.split()
                check(ok == b"ok", f"bad receipt {p.name}")
                yield tag.decode()
        kinds = []
        for i, (k, it) in enumerate(groupby(tags(), lambda x: x if x.endswith("_eval") else "train")):
            kinds.append(k)
            g[i].update(it)
        check(kinds == ["train", "dev_eval"] * 12 + ["test_eval"], "receipt order " + p.name)
    check(g[0]["demo"] == read("shared/dsl_bc/bc_log.json")["demo_steps"], "BC ledger")
    def model(path, count, parent=None):
        m = read(path + "/train_log.json")["meta"]
        check(count == m["env_steps_trained"], path)
        if parent is not None:
            check(Path(m["init_ckpt"]) == RUN / parent / "model_final.pt", path + " parent")
        raw(RUN / path / "model_final.pt")
        return {k: m[k] for k in ("seed", "env_steps_trained", "final_train_success_rate")}
    model("shared/rg_v1", g[0]["skill_train"])
    model("shared/cb_v1", g[0]["combat"])
    out = {}
    starts = [2, 8, 12, 16, 20, 24]
    for a, lo, hi in zip(ARMS, starts, starts[1:]):
        root = f"branches/{a}/"
        c = sum(g[lo:hi], g[0] + g[1])
        t = sum(c.values()) - c["dev_eval"]
        d = dict(steps=dict(c), training=t, train_and_dev=sum(c.values()), delta_400k=t-400000)
        if c["skill_train"] > g[0]["skill_train"]:
            d["rg_v2"] = model(root+"rg_v2", g[lo]["skill_train"], "shared/rg_v1")
        d["r2"] = model(root+"combat_r2", g[hi-4]["combat"], "shared/cb_v1")
        d["r3"] = model(root+"combat_r3", g[hi-2]["combat"], root+"combat_r2")
        for r in [2, 3]:
            pd = read(root+f"round{r}_P_D.json")
            d[f"contract{r}"] = {k: v for k, v in pd["D"].items() if k != "hypothesis"}
            d[f"train_plan{r}"] = (read(root+"round2_P_mid_reorg.json")
                                   if a == "F11" and r == 2 else pd["P"])["regroup_version"]
        d["test_plan"] = read(root+"final_plan.json")["regroup_version"]
        d["cards"] = {r: read(root+f"card_r{r}.json")["versions"]
                      for r in (["2_mid","2","3"] if a=="F11" else ["2","3"])}
        if (RUN/root/"dev_select_admission.json").is_file():
            d["admission"] = read(root+"dev_select_admission.json")
        out[a] = d
    check(all(out["F11"][f"contract{r}"] == out["F11_ReplayEnd"][f"contract{r}"] for r in [2, 3]),
          "replay contract mismatch")
    return dict(arms=out, shared_training=sum(g[0].values()), shared_dev=sum(g[1].values()),
                physical_steps=dict(sum(g, Counter())), phases=g)


def earlier():
    def historical(study, names, key="won"):
        ds = {k:read(f"../{study}/evals/{k}.json") for k in names}
        for d in ds.values():
            assert_paired(ds[names[0]], d)
        return {k:[int(e[key]) for e in d["episodes"]] for k,d in ds.items()}

    z = historical("llm_goal_regroup_20261210_v2", ["dense_goal","sparse_goal"], "skill_success")
    x = historical("bicoskill_v5_p01_s1230", ["measured_0", "prior_0", "local_0", "shrink", "perm_1_0", "global"])
    names = ["llm_revised_contract", "fixed_old_contract", "non_llm_heuristic", "parent_A0"]
    y = historical("bicoskill_v51_stage3_s1330", [p+"__"+n for p in ("pnew","pold") for n in names]+["pnew__base_none"])
    def report(data, ref):
        return dict(wins={k:sum(v) for k,v in data.items()},
                    pairs={k:compare(data[ref],v) for k,v in data.items() if k != ref})
    v41 = {}
    for k in ["P_early__K_early", "P_early__K_mature", "P_mature__K_early",
              "P_mature__K_mature", "P_shuffled__K_mature", "v41_general_770k"]:
        d = read("../bicoskill_v41_s101/evals/confirm_test_300__"+k+".json")
        if not v41:
            ref = d
        assert_paired(ref,d)
        check(d["outcomes"] == [int(e["won"]) for e in d["episodes"]], "v41 mismatch")
        v41[k] = np.array(d["outcomes"])
    historical_interaction = effect(v41["P_mature__K_mature"] - v41["P_early__K_mature"]
                                    - v41["P_mature__K_early"] + v41["P_early__K_early"],True)
    perf = {k:v.tolist() for k,v in v41.items()}
    p3 = {}
    for suite in ("blind300","blind6v6"):
        a,b = [read(f"../bicoskill_v5_p3_s1230/blind_evals/{suite}__{k}.json") for k in ("F11","F10")]
        assert_paired(a,b)
        p3[suite] = compare(a["outcomes"],b["outcomes"])
    return dict(goal=report(z,"dense_goal"), feedback=report(x,"measured_0"),
                stage3=report(y,"pnew__llm_revised_contract"),
                v41=report(perf,"P_mature__K_mature"),v41_interaction=historical_interaction,
                v41_regroup=compare(perf["v41_general_770k"],perf["P_early__K_mature"]),p3=p3)


def card_evidence(data):
    out = {}
    for a in ("F11","F01","F11_ReplayEnd"):
        out[a] = {}
        for r,c in data["arms"][a]["cards"].items():
            row = {"none_wins":c["none"]["overall_wins"]}
            for k in ("rg_v1","rg_v2"):
                v = c[k]
                # The legacy logger recorded a rounded ratio over non-null
                # terminals. Only use counts if the fraction is unambiguous.
                options = [(u,n) for n in range(1,v["triggered_spread"]+1) for u in range(n+1)
                           if round(u/n,4)==v["local_success_rate"]]
                check(len(options)==1 and options[0][1]==v["triggered_spread"],"ambiguous denominator")
                row[k] = dict(local=options[0],team_wins=v["overall_wins"],
                              saved=v["spread_saved"],lost=v["spread_lost"])
                check(v["overall_wins"]-row["none_wins"]==v["spread_saved"]-v["spread_lost"], "card count")
            out[a][r] = row
    return out


def main():
    ps = panels()
    a, rowa = panel_stats("blind300", ps["blind_300"])
    b, rowb = panel_stats("blind6v6", ps["blind_6v6"])
    budget_data = budget()
    check(budget_data["physical_steps"]["test_eval"] == a["test_steps"], "5v5 journal mismatch")
    out = dict(panels=read("sealed_hashes.json"), blind300=a, blind6v6=b, budget=budget_data, prior=earlier())
    out["dev_evidence"] = card_evidence(budget_data)
    if (RUN/"v52_summary.json").exists():
        official = read("v52_summary.json")
        check(official["native_steps"]==budget_data["physical_steps"], "global ledger")
        for k,v in budget_data["arms"].items():
            check(v["training"] == official["branch_train_steps"][k], "summary vs receipts " + k)
        for field, s in (("blind_300",a),("blind_6v6",b)):
            check(s["all"]["wins"] == {k:v["wins"] for k,v in official[field].items()}, field)
        out["official_summary_counts_verified"] = True
    raw(ROOT/"paper_coev/coev_v52/run_v52_coev_main.py")
    with (HERE/"pairs.csv").open("w",newline="") as f:
        writer = csv.DictWriter(f,fieldnames=rowa[0].keys())
        writer.writeheader()
        writer.writerows(rowa+rowb)
    for filename, data in (("audit.json",out),("sources.json",MANIFEST)):
        (HERE/filename).write_text(json.dumps(data, indent=2, sort_keys=True, allow_nan=False)+"\n")
    print("Verified",len(rowa),len(rowb),a["all"]["wins"],b["all"]["wins"])
    print("Interactions",a["all"]["interaction"],b["all"]["interaction"])


if __name__ == "__main__":
    main()
