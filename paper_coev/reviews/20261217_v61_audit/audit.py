"""Offline review of the 16 Dec runs. No simulator, training, or planner calls."""
import json
import sys
from collections import Counter
from pathlib import Path
from statistics import mean

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parents[2]))
from paper_coev.coev_v5.ledger_env import read_journal
from paper_coev.coev_v5.protocol_v5 import Exclusions, FROZEN, sha
from paper_coev.coev_v52b.stats import compare, holm
from paper_coev.coev_v53.study_v53 import candidates_generic
from paper_coev.coev_v61 import p1_p3_coev as v
from paper_coev.protocol import assert_paired, digest, save_json, validate_panel

read, check = v.read, v.require
R = v.DIR
P0 = R.parent / "bicoskill_v61_p0_s1610"
V6 = R.parent / "bicoskill_v6_functional_s1600"
BB, A, AB = "backbone_base", "diag_p1_forced_b0", "diag_p1_forced_b1_melee"
OLD, GEN1, GEN3 = "p3_old_tactic", "gen_eq_p1", "gen_eq_p3"
TARGET = "spread_balanced"


def journal(folder, expected):
    files = sorted(folder.glob("worker_*.steps"))
    check(bool(files), str(folder))
    totals = sum((read_journal(f) for f in files), Counter())
    if (folder / "steps.json").exists():
        check(totals == Counter(read(folder / "steps.json")), str(folder))
    check(totals == Counter(expected), str(folder))
    return totals


def tel(e):
    return e["planner_telemetry"]


def cell(e):
    return tel(e)["opening_cell"]


def action(e):
    return tel(e)["actions_sha256"]


def load_group(panel, paths, lock_sha=None):
    data = {}
    for key, path in paths.items():
        d = read(path)
        assert_paired(next(iter(data.values()), d), d)
        check(d["panel_sha256"] == panel["sha256"], str(path))
        if lock_sha:
            check(d["lock_sha256"] == lock_sha, str(path))
        eps = d["episodes"]
        check(len(eps) == d["n"] == panel["n_episodes"], str(path))
        check([int(e["won"]) for e in eps] == d["outcomes"] and sum(d["outcomes"]) == d["wins"], str(path))
        for e, c in zip(eps, panel["cases"], strict=True):
            check(e["case_id"] == c["case_id"] and e["seed"] == c["seed"], str(path))
            check(action(e) and cell(e) == v.opening_cell_from_label(e["opening_regime"]), str(path))
        if "steps" in d:
            check(sum(d["steps"].values()) == sum(e["ep_len"] for e in eps), str(path))
        data[key] = d
    return data


def paired(rows, ref):
    d = compare([e["won"] for e in rows], [e["won"] for e in ref])
    d["action_changes"] = sum(action(e) != action(b) for e, b in zip(rows, ref, strict=True))
    return d


def skill_summary(rows, cls):
    events = [h for e in rows for h in tel(e)["skill_events"] if h["skill_class"] == cls]
    return dict(triggered=len(events), local_success=sum(h["local_success"] for h in events),
                support_used=sum(h["support_person_steps"] > 0 for h in events),
                support_person_steps=sum(h["support_person_steps"] for h in events),
                exit_reasons=Counter(h["exit_reason"] for h in events))


def describe(data):
    rows = {k: d["episodes"] for k, d in data.items()}
    out = {}
    for group in ("all", *v.CELLS, "in_scope", "outside"):
        def in_group(e):
            if group in ("in_scope", "outside"):
                return (e["opening_regime"]["melee_count"] < 3) == (group == "in_scope")
            return group == "all" or cell(e) == group
        idx = [i for i, e in enumerate(rows[BB]) if in_group(e)]
        if not idx:
            continue
        sub = {k: [s[i] for i in idx] for k, s in rows.items()}
        z = dict(n=len(idx), wins={k: sum(e["won"] for e in s) for k, s in sub.items()})
        z["AB_vs_A"] = paired(sub[AB], sub[A])
        z["AB_vs_BB"] = paired(sub[AB], sub[BB])
        z["AB_vs_GEN3"] = paired(sub[AB], sub[GEN3]) if GEN3 in sub else None
        z["A_vs_BB"] = paired(sub[A], sub[BB])
        z["P1_events"] = {k: skill_summary(sub[k], "cross_role_parallel") for k in (A, AB)}
        if group == TARGET:
            z["engage_spread_mean"] = {k: round(mean(e["bd"]["engage_spread"] for e in s), 5)
                                       for k, s in sub.items()}
            z["r2"] = {}
            for key in (OLD, "coev_candidate"):
                if key not in sub:
                    continue
                s = sub[key]
                counts = Counter()
                flips = {}
                for cur, base in zip(s, sub[AB], strict=True):
                    opening = next((h for h in tel(cur)["skill_events"] if h["skill_class"] == "opening_pre"), {})
                    label = opening.get("exit_reason", "not_triggered") + "/" + str(opening.get("local_success"))
                    counts[label] += 1
                    flips.setdefault(label, Counter())[str(int(cur["won"]) - int(base["won"]))] += 1
                z["r2"][key] = dict(vs_P1=paired(s, sub[AB]), exits=counts, outcome_changes=flips,
                                    after=skill_summary(s, "cross_role_parallel"))
        out[group] = z
    # Post hoc diagnostic. The gate is a function of the initial observation only.
    # Select entire observed episodes, never splice actions or choose by outcome.
    out["post_hoc_scoped_general"] = {}
    for tag in (GEN1, GEN3):
        if tag not in rows:
            continue
        hybrid = [gen if base["opening_regime"]["melee_count"] < 3 else base
                  for gen, base in zip(rows[tag], rows[BB], strict=True)]
        out["post_hoc_scoped_general"][tag] = dict(
            wins=sum(e["won"] for e in hybrid), AB_vs_hybrid=paired(rows[AB], hybrid))
    return out


def v6_check(panels):
    lock = read(V6 / "test_lock.json")
    full, uncon = "bicoskill_v6_full", "unconstrained_functional"
    check(lock["plans"][BB] == lock["plans"][full] == lock["plans"][uncon], "V6 plans")
    state = read(V6 / "state_adaptive.json")
    check(not state["final_plan"] and not lock["plans"][full]["entries"], "V6 skill count")
    out = {"train_steps": state["total_native_train_steps"], "blind": {}, "calib": {}}
    spawn = panels["ood_spawn_150"]
    natural = candidates_generic(spawn["suite"], spawn["seed"], 1 + spawn["cases"][-1]["seed"] - spawn["seed"], regime="in_dist")
    natural_resets = {c["seed"]: digest(c["reset_config"]) for c in natural}
    out["spawn_equal_to_natural"] = sum(natural_resets[c["seed"]] == digest(c["reset_config"])
                                         for c in spawn["cases"])
    for name, panel in panels.items():
        if name.startswith("dev"):
            continue
        paths = {f.stem: f for f in sorted((V6 / "blind" / name).glob("*.json"))}
        data = load_group(panel, paths, sha(V6 / "test_lock.json"))
        for k in (full, uncon):
            p = paired(data[k]["episodes"], data[BB]["episodes"])
            check(p["action_changes"] == p["saved"] == p["lost"] == 0, "V6 mismatch")
        out["blind"][name] = {k: d["wins"] for k, d in data.items()}
    files = {BB: V6 / "dev/calib_backbone_base.json"}
    for r in state["rounds"]:
        tag = f'adaptive_r{r["round"]}'
        mode = "scoped_target" if r["round"] < 3 else "scoped_support_nearest_melee"
        files[tag] = V6 / "dev" / (tag + "_calib") / (mode + ".json")
    calib = load_group(panels["dev_calib_150"], files)
    target = {k: [e for e in d["episodes"] if cell(e) == TARGET] for k, d in calib.items()}
    for k, rows in target.items():
        events = [h for e in rows for h in tel(e)["skill_events"]]
        out["calib"][k] = dict(wins=sum(e["won"] for e in rows), n=len(rows), triggered=len(events),
                               local_success=sum(h["local_success"] for h in events), vs_BB=paired(rows, target[BB]))
    return out


def check_p0(panel):
    files = {p.stem[5:]: p for p in sorted(P0.glob("eval_*.json"))}
    data = load_group(panel, files)
    record = read(P0 / "p0_audit.json")
    check(record["panel_sha"] == panel["sha256"] and record["backbone_sha"] == sha(v.BACKBONE_CKPT), "P0")
    journal(P0 / "native_p0", sum((Counter(x["steps"]) for x in data.values()), Counter()))
    for key, row in record["rows"].items():
        eps = data[key]["episodes"]
        stats = paired(eps, data["direct_backbone"]["episodes"])
        check(stats.pop("action_changes") == row["action_hash_diffs"], key)
        check(stats == row["paired_vs_direct"] and data[key]["wins"] == row["wins"], key)
        check(sum(tel(e)["any_skill_triggered"] for e in eps) == row["triggered_episodes"], key)
    return record["rows"]


def check_dmawm():
    base = R.parent / "bicoskill_v53_1m_s1530"
    folder = base / "official_baselines"
    end = read(folder / "train_dmawm_405k_s101/training_exit.json")
    check(end["status"] == "training_loop_returned", "DMAWM")
    out = {k: end[k] for k in ("real_env_steps", "imagination_steps_total")}
    for key in ("blind_300", "ood_spawn_150", "ood_roster_150"):
        d = read(folder / "evals" / f"{key}__official_dmawm_405k.json")
        ref = read(base / "blind" / key / "guided_r7_route.json")
        assert_paired(d, ref)
        panel = validate_panel(read(base / "panels" / (key + ".json")))
        check(panel["sha256"] == d["panel_sha256"] == ref["panel_sha256"], key)
        check(d["outcomes"] == [e["won"] for e in d["episodes"]] and sum(d["outcomes"]) == d["wins"], key)
        out[key] = dict(panel=panel["sha256"], wins=d["wins"], n=d["n"], v53_full=ref["wins"])
        if key == "blind_300":
            short = read(base / "blind/blind_300/guided_r3_global_best.json")
            assert_paired(d, short)
            out["v53_r3_vs_dmawm"] = compare(short["outcomes"], d["outcomes"])
    return out


def training(protocol, plans):
    recs, out = {}, {}
    for tag in ("p1_xrole", "p3_old_r2", "p3_coev_r2"):
        rec = read(R / "skills" / tag / "receipt.json")
        recs[tag] = rec
        check(rec["backbone_sha"] == protocol["backbone_sha"], tag)
        steps = 0
        for role, suffix in (("primary", "P"), ("support", "S")):
            if rec[role + "_ckpt"] is None:
                continue
            ckpt = Path(rec[role + "_ckpt"])
            log = read(ckpt.parent / "train_log.json")
            check(log["init_sha"] == rec["backbone_sha"], tag)
            check(sha(ckpt) == log["final_sha"] == rec[role + "_sha"], tag)
            ledger = journal(R / f"native_train_{tag}_{suffix}", rec["ledger_" + role])
            a = log["audit"]
            check(a == rec["audit_" + role] and a["dead_slots_in_train_mask"] == 0, tag)
            check(ledger == Counter(pre_option=a["pre_trigger_steps"], skill_train=a["active_skill_steps"],
                                    combat=a["post_handover_steps"]), tag)
            steps += sum(ledger.values())
            out[tag + "_" + role] = dict(steps=ledger, total=sum(ledger.values()), seed=log["seed"],
                rounds=log["history"][-1]["update"], optimizer_steps=log["grad_updates"],
                audit=a, sha=log["final_sha"])
        check(steps == rec["total_native_steps"], tag)
    for tag in (GEN1, GEN3):
        rec = read(R / "general" / tag / "receipt.json")
        log = read(R / "general" / tag / "train_log.json")["meta"]
        check(log["init_ckpt"] == protocol["backbone"] and plans[tag]["backbone"] == rec["ckpt"], tag)
        check(sha(rec["ckpt"]) == rec["final_sha"], tag)
        total = sum(journal(R / ("native_gen_" + tag), rec["ledger"]).values())
        check(total == rec["total_steps"] == log["env_steps_trained"], tag)
        out[tag] = dict(total=total, seed=log["seed"], sha=rec["final_sha"])
    for name, plan in plans.items():
        if name not in (GEN1, GEN3):
            check(plan["backbone"] == protocol["backbone"], name)
        for ent in plan["entries"]:
            rec = recs["p3_old_r2" if ent["contract"]["skill_class"] == "opening_pre" else "p1_xrole"]
            check(all(ent[k] == rec[k] for k in ("contract", "primary_ckpt", "support_ckpt")), name)
    return out, recs


def check_call(tag, expected):
    folder = R / "calls" / tag
    record = read(folder / "accepted.json")
    run = folder / record["attempt"]
    result = read(run / "result.json")
    check(result["status"] == "complete" and result["returncode"] == 0, tag)
    check(result["model_reported"] == record["model"] == v.MODEL, tag)
    prompt, schema = (run / "prompt.txt").read_text(), read(run / "schema.json")
    check(digest([prompt, schema, v.MODEL]) == record["input"], tag)
    check(read(run / "response.json") == record["answer"] == expected, tag)
    v.Draft202012Validator(schema).validate(expected)
    return json.loads(prompt.splitlines()[-1])


def development(panels, recs, plans):
    exp = load_group(panels["dev_explore_120"], {k: R / f"dev/explore_{k}.json" for k in ("base", "after_p1")})
    files = {BB: R / "dev/calib_base.json", GEN1: R / "dev/calib_gen_eq_p1.json"}
    for tag in recs:
        for f in sorted((R / "dev" / ("calib_" + tag)).glob("*.json")):
            files[tag + "/" + f.stem] = f
    data = load_group(panels["dev_calib_150"], files)
    chosen = data["p1_xrole/scoped_support_nearest_melee"]
    summary = {BB: data[BB], GEN1: data[GEN1], AB: chosen, A: data["p1_xrole/scoped_support_none"],
               OLD: data["p3_old_r2/scoped_target"], "coev_candidate": data["p3_coev_r2/scoped_target"]}
    charges = {"dev_base": [exp["base"], data[BB]], "exp_p1": [exp["after_p1"]], "calib_gen1": [data[GEN1]]}
    reports, choices = {}, {}
    for tag, short in (("p1_xrole", "p1"), ("p3_old_r2", "old"), ("p3_coev_r2", "coev")):
        cand = {k.split("/")[1]: d for k, d in data.items() if k.startswith(tag + "/")}
        charges["calib_" + tag] = list(cand.values())
        contract = read(R / "decisions" / ("p1_contract.json" if short == "p1" else f"p3_d2_{short}.json"))
        check(contract == recs[tag]["contract"], tag)
        card, expand = v.summarize_calib_card(data[BB] if short == "p1" else chosen, cand,
                                             contract, data[GEN1] if short == "p1" else None)
        check(card == read(R / "decisions" / f"calib_card_{tag}.json"), tag)
        reports[short] = card
        dec = read(R / "decisions" / ("p1_adopt_llm.json" if short == "p1" else f"p3_adopt_{short}.json"))
        check(card == check_call("adopt_" + tag, dec), tag)
        det = v.deterministic_scoped_selector(card, expand)
        if short == "p1":
            check(det == read(R / "decisions/p1_adopt_det.json"), tag)
        else:
            msg = check_call(f"contract_branch_{short}_tactic_r2", contract)
            current = exp["base" if short == "old" else "after_p1"]
            check(msg["explore_diagnostics"] == v.summarize_explore_diagnostics(current), tag)
            mem = msg["prior_candidate_memory"]
            check(len(mem) == len(msg["current_active_plan"]) == int(short == "coev"), tag)
            if mem:
                check(mem[0]["calib_card"] == reports["p1"] and mem[0]["contract"] == recs["p1_xrole"]["contract"], tag)
            check((dec["decision"] == "disable") == (len(plans[OLD if short == "old" else AB]["entries"]) == 1), tag)
        choices[short] = {k: [d["decision"], d["chosen_support_mode"]] for k, d in (("llm", dec), ("rule_replay", det))}
    costs = {k: journal(R / ("native_" + k), sum((Counter(d["steps"]) for d in ds), Counter()))["dev_eval"]
             for k, ds in charges.items()}
    return dict(explore={k: v.summarize_explore_diagnostics(d) for k, d in exp.items()}, costs=costs,
                choices=choices, calib=describe(summary), reports=reports)


def main():
    check(all(sha(p) == h for p, h in FROZEN.items()), "frozen evaluator")
    history = Exclusions.historical(V6)
    check(history.files == read(V6 / "protocol.json")["history"], "history")
    def panels(folder):
        out = {}
        for f in sorted((folder / "panels").glob("*.json")):
            panel = validate_panel(read(f))
            for case in panel["cases"]:
                history.add(case)
            out[f.stem] = panel
        return out
    v6 = panels(V6)
    p0 = panels(P0)["p0_identity_60"]
    current = panels(R)
    protocol = read(R / "protocol.json")
    check(len(history.files) + len(v6) + 1 == protocol["history_excluded_count"], "prior inventory")
    lock = read(R / "test_lock.json")
    plans = lock["plans"]
    check(sha(v.BACKBONE_CKPT) == protocol["backbone_sha"] == lock["backbone_sha"], "parent")
    check(lock["panels"] == protocol["panels"] == {k: p["sha256"] for k, p in current.items()}, "panels")
    saved = read(R / "v61_results.json")
    sources = saved["source"]
    check(set(sources) == set(plans) and all(plans[k] == plans[s] for k, s in sources.items()), "alias")
    check(plans[AB] == plans["p1_adopted"] == plans["p3_coev_full"], "identical deployment")
    check(len({digest(p) for p in plans.values()}) == len(set(sources.values())) == 6, "deduplication")
    train, recs = training(protocol, plans)
    out = dict(dmawm=check_dmawm(), v6=v6_check(v6), p0=check_p0(p0), history_panels_before_v6=len(history.files),
               lock_sha=sha(R / "test_lock.json"), sources=sources, train=train, panels=protocol["panels"],
               dev=development(current, recs, plans), blind={}, geometry_v6={}, multiple_colossi={})
    for key, p in v6.items():
        out["geometry_v6"][key] = Counter(c["geometry"] for c in p["cases"])
    native = Counter()
    for key, p in current.items():
        out["multiple_colossi"][key] = sum(c["reset_config"]["team_gen"]["ally_team"].count("colossus") >= 2 for c in p["cases"])
        if key.startswith("dev"):
            continue
        files = {s: R / "blind" / key / (s + ".json") for s in sorted(set(sources.values()))}
        data = load_group(p, files, out["lock_sha"])
        if key != "blind_6v6_150":
            native += sum((Counter(d["steps"]) for d in data.values()), Counter())
        stats = describe(data)
        stats["pairs"] = {x + "_vs_" + y: paired(data[x]["episodes"], data[y]["episodes"])
                          for x, y in [(AB, k) for k in (BB, GEN1, GEN3, OLD, A)] + [(GEN3, BB)]}
        out["blind"][key] = stats
        if key == "blind_300":
            for k, obj in saved[key].items():
                check(data[sources[k]]["wins"] == obj["wins"] and data[sources[k]]["n"] == obj["n"], k)
            for k, obj in saved["tests"].items():
                x, y = k.split("_vs_")
                check(compare(data[sources[x]]["outcomes"], data[sources[y]]["outcomes"]) == obj, k)
    out["native_5v5_test"] = journal(R / "native_blind_5v5_00", native)
    out["exploratory_holm_GEN3_vs_AB_across_three_panels"] = holm({
        k: d["pairs"][AB + "_vs_" + GEN3]["p"] for k, d in out["blind"].items()})
    save_json(HERE / "audit.json", out)
    print("Verified V6, P0 and V6.1. V6.1 lock", out["lock_sha"])
    print("Planner and replay", out["dev"]["choices"])
    for k, d in out["blind"].items():
        print(k, d["all"]["wins"], d["pairs"][AB + "_vs_" + GEN3])


if __name__ == "__main__":
    main()
