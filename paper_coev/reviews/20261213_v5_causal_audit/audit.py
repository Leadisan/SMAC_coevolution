"""Read-only replay of V5 s1230 receipts. No environment creation, model calls or training.

Run from RSI-STAR with baselines/.venv-marl/bin/python -B paper_coev/reviews/20261213_v5_causal_audit/audit.py.
The default audit does not inspect blind results. --completed-blind requires both final reports.
"""
import argparse
import hashlib
import itertools
import json
import sys
from collections import Counter
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
PAPER = HERE.parents[1]
sys.path.insert(0, str(PAPER.parent))
from paper_coev.coev_v5.llm_driver import EventAudit, parse_json
from paper_coev.coev_v5.protocol_v5 import information_gate, compare
from paper_coev.protocol import (assert_paired, case_to_spec, digest, paired_stats,
                                 save_json, validate_panel)

P1, P2, P3 = [PAPER / "runs" / f"bicoskill_v5_{stage}_s1230" for stage in ("p01", "p2", "p3")]
BRANCHES = ("F00", "F10", "F01", "F11")
SOURCES = {}


def check(valid, label):
    if not valid:
        raise ValueError(str(label))


def sha(data):
    return hashlib.sha256(data).hexdigest()


def read(path):
    raw = path.read_bytes()
    SOURCES[str(path.relative_to(PAPER))] = sha(raw)
    return json.loads(raw)


def calls():
    sessions = set()
    counts = {}
    for root, expected in zip([P1, P2, P3], [10, 3, 11]):
        totals = Counter()
        for f in sorted((root / "calls").rglob("result.json")):
            p, r = f.parent, read(f)
            check(r["status"] == "complete" and not r["returncode"], f)
            schema = read(p / "schema.json")
            check(r["schema_sha256"] == digest(schema), p)
            check(sha((p / "prompt.txt").read_bytes()) == r["prompt_sha256"], p)
            ev = (p / "events.jsonl").read_bytes()
            check(sha(ev) == r["events_sha256"], p)
            audit = EventAudit("agy", r["model_requested"], r["cwd"], schema)
            for line in ev.decode().splitlines():
                audit.feed(parse_json(line))
            check(audit.result() == read(p / "response.json"), p)
            check(digest(audit.result()) == r["response_sha256"], p)
            check(audit.reported == r["model_reported"] == r["model_requested"], p)
            check(audit.session == r["conversation_id"] and audit.session not in sessions, p)
            sessions.add(audit.session)
            totals[audit.reported] += 1
        check(sum(totals.values()) == expected, root)
        counts[root.name] = totals
    return dict(unique_sessions=len(sessions), audited_calls=counts)


def check_lineage():
    """Match P2 and P3 call outputs to saved contracts/plans and P3 prompt inputs to the previous card."""
    def verify(root, call, artifact):
        check(read(root / "calls" / call / "response.json") == read(root / artifact), call)
    for call in ("contract_D0", "contract_D1_revised"):
        verify(P2, call, call + ".json")
    verify(P2, "upper_replan", "p2_upper_plan.json")
    for call in ("llm_only_dsl", "init_P0_D0"):
        verify(P3, call, call + ".json")
    verify(P3, "F00_end_replan", "F00_end_replan_plan.json")
    first = read(P3 / "init_P0_D0.json")
    for b in BRANCHES:
        previous = read(P3 / "shared/card_C1.json")
        for r in (2, 3):
            rec = read(P3 / "branches" / b / f"round{r}_P_D.json")
            expected = {"P": first["plan"], "D": first["contract"]}
            if b != "F00":
                suffix = {"F10": "plan", "F01": "contract", "F11": "joint"}[b]
                folder = P3 / "calls" / f"{b}_r{r}_{suffix}"
                answer = read(folder / "response.json")
                check(json.dumps(previous, sort_keys=True) in (folder / "prompt.txt").read_text(), folder)
                if b == "F11":
                    expected = {"P": answer["plan"], "D": answer["contract"]}
                else:
                    expected["P" if b == "F10" else "D"] = answer
            check(rec == expected, (b, r))
            previous = read(P3 / "branches" / b / f"card_r{r}.json")
        if b in ("F10", "F11"):
            verify(P3, b + "_final_plan", f"branches/{b}/final_plan.json")
            prompt = P3 / "calls" / (b + "_final_plan") / "prompt.txt"
            check(json.dumps(previous, sort_keys=True) in prompt.read_text(), prompt)
    return dict(p2_output_files_match=True, p3_output_files_match=True,
                p3_r2_r3_feedback_prompts_match=True, p3_final_F10_F11_prompts_match=True)


def evaluate_files(folder, panel, labels, prefix=""):
    validate_panel(panel)
    keys = [(c["case_id"], c["seed"]) for c in panel["cases"]]
    out = {}
    for k in sorted(set(labels)):
        path = folder / (prefix + k + ".json")
        ev = read(path)
        eps = ev["episodes"]
        check(ev["panel_sha256"] == panel["sha256"], path)
        check([(e["case_id"], e["seed"]) for e in eps] == keys, path)
        check(len(eps) == ev["n"] == panel["n_episodes"], path)
        check([int(e["won"]) for e in eps] == ev["outcomes"], path)
        check(sum(ev["outcomes"]) == ev["wins"], path)
        check(all(x in (0, 1) for x in ev["outcomes"]), path)
        other = next(iter(out.values()), ev)
        assert_paired(other, ev)
        check(all(a["opening_regime"] == b["opening_regime"]
                  for a, b in zip(eps, other["episodes"])), path)
        out[k] = ev
    return out


def hindsight(files, partitions):
    """Diagnostics on observed complete rollouts only. No executable plan selection."""
    matrix = np.asarray([v["outcomes"] for v in files.values()], dtype=int)
    opening = [e["opening_regime"] for e in next(iter(files.values()))["episodes"]]
    bounds = {}
    for fields in partitions:
        groups = [tuple(x[k] for k in fields) for x in opening]
        wins = sum(int(matrix[:, [x == s for x in groups]].sum(1).max()) for s in set(groups))
        bounds["+".join(fields)] = dict(groups=len(set(groups)), hindsight_wins=wins)
    return dict(n=len(opening), candidate_count=len(matrix), fixed_best=int(matrix.sum(1).max()),
                by_group=bounds, per_case_best=int(matrix.max(0).sum()),
                all_lost=Counter(op["melee_bucket"] for op, w in zip(opening, matrix.max(0)) if not w))


def first_stage():
    panel = read(P1 / "frozen_panels.json")["panels"]["dev_select_200"]
    rec = read(P1 / "select_complete.json")
    labels = rec["evaluated_as"]
    files = evaluate_files(P1 / "evals", panel, labels.values())
    for k in files:
        check(SOURCES[str((P1 / "evals" / (k + ".json")).relative_to(PAPER))]
              == rec["file_sha256"][k], k)
    ev = {k: files[v] for k, v in labels.items()}
    gate = information_gate(ev, 2)
    old = read(P1 / "audit.json")
    check(all(old[k] == v for k, v in json.loads(json.dumps(gate)).items()), "P1 gate")
    plans = read(P1 / "frozen_plans.json")["plans"]
    wide = {k: v for k,v in files.items() if plans[k]["max_distance"] == 99}
    fields = [("spawn_layout", "melee_bucket", "rare_flag")]
    coverage = [len({tuple(plans[k]["routes"][i]) for k in wide}) for i in range(12)]
    return dict(**gate, wins={k: v["wins"] for k, v in ev.items()},
                between_repeats=compare(ev["measured_0"], ev["measured_1"]),
                hindsight=hindsight(files, fields), cap99_hindsight=hindsight(wide, fields),
                cap99_routes_observed_per_context=coverage,
                unique_plans=len(files), panel_sha=panel["sha256"])


def interaction(rows):
    # Resample whole paired cases, preserving all four binary outcomes on each draw.
    a, b, c, d = [np.asarray(ev["outcomes"], dtype=int) for ev in rows]
    j = d - b - c + a
    rng = np.random.default_rng(20261213)
    means = np.concatenate([rng.choice(j, (1000, len(j))).mean(1) for _ in range(50)])
    return dict(n=len(j), net=int(j.sum()), delta_pp=100 * float(j.mean()),
                case_histogram=dict(Counter(j.tolist())),
                percentile95_pp=np.percentile(100 * means, [2.5, 97.5]).tolist(),
                n_resamples=len(means), seed=20261213)


def contrast(a, b):
    ps = paired_stats(a, b)
    ps["delta_pp"] = 100 * ps["net"] / ps["n"]
    return ps


def first_window(a, b):
    # Conditioning on the same set of activated cases does not verify identical hidden states.
    from paper_coev.vec_env import exact_mcnemar
    def first(ev):
        return {e["case_id"]: recs[0] for e in ev["episodes"]
                if (recs := e["planner_telemetry"]["peel_records"])}
    ra, rb = first(a), first(b)
    check(ra.keys() == rb.keys(), "different sets of first activations")
    stats = {}
    for field in ("skill_success", "peel_alive", "extra_casualty"):
        stats[field] = exact_mcnemar([int(ra[x][field]) for x in ra], [int(rb[x][field]) for x in ra])
    return dict(n=len(ra), binary_metrics=stats,
                mean_fire_fraction=[float(np.mean([r["cover_fire_rate"] for r in s.values()]))
                                    for s in (ra, rb)])


def role_stage():
    panel = read(P2 / "panels/p2_eval_panel_120.json")
    forks = ["fixed_D0", "llm_revised_D1", "random_D_rand"]
    modes = ["none", "peel_only", "cover_only", "both"]
    files = ["fixed_plan_" + k for k in forks] + ["j2x2_" + k for k in modes]
    data = evaluate_files(P2 / "evals", panel, files)
    ev = {name: data[f] for name, f in zip(forks + modes, files)}
    telemetry = {}
    for k, v in ev.items():
        t = [e["planner_telemetry"] for e in v["episodes"]]
        check(all(x["step_count"] == e["ep_len"] == sum(x["role_steps"].values())
                  for x, e in zip(t, v["episodes"])), k)
        rs = [r for x in t for r in x["peel_records"]]
        telemetry[k] = dict(wins=v["wins"], triggered_cases=sum(x["peel_triggers"] > 0 for x in t),
                            triggers=sum(x["peel_triggers"] for x in t), recorded=len(rs),
                            successes=sum(int(r["skill_success"]) for r in rs),
                            concurrent_steps=sum(x["role_steps"]["peel_concurrent"] for x in t))
    pairs = [(0, 1), (2, 1), (3, 1), (1, 6), (3, 4), (3, 5), (3, 6), (4, 6), (5, 6)]
    keys = list(ev)
    contrasts = {keys[a] + "_to_" + keys[b]: contrast(ev[keys[a]], ev[keys[b]]) for a, b in pairs}
    windows = {keys[a] + "_to_" + keys[b]: first_window(ev[keys[a]], ev[keys[b]])
               for a, b in [(0, 1), (4, 6)]}
    roster = {}
    for bucket in ["balanced", "melee_heavy", "ranged_only"]:
        cut = {k: dict(episodes=[x for x in ev[k]["episodes"] if x["opening_regime"]["melee_bucket"] == bucket])
               for k in modes}
        roster[bucket] = contrast(cut["peel_only"], cut["both"])
    parts = [("melee_bucket",), ("melee_bucket", "spawn_layout")]
    return dict(panel_sha=panel["sha256"], telemetry=telemetry, contrasts=contrasts,
                first_window=windows, peel_to_both_by_roster=roster,
                hindsight_four=hindsight({k: ev[k] for k in modes}, parts),
                hindsight_seven=hindsight(ev, parts),
                interaction=interaction([ev[k] for k in modes]),
                tier1_unpaired={f.stem: read(f) for f in P2.glob("tier1_*.json")},
                contracts={f.stem: read(f) for f in P2.glob("contract_*.json")},
                upper_mode=read(P2 / "p2_upper_plan.json")["role_mode"])


def visibility_test():
    # Synthetic observation matrices for the existing metric, not SC2 rollouts.
    from paper_coev.coev_v5_loop.p2_multirole import StrictPeelCoverTask, get_obs_layout
    layout = get_obs_layout("protoss")
    own, enemy, width = [layout[k] for k in ("own_start", "enemy_start", "enemy_feat")]
    obs = np.zeros((5, layout["total"]), np.float32)
    obs[:, own:own + 2] = 1
    obs[0, own:own + 2] = .4
    obs[:, own + 4] = 1
    for offset in (enemy, enemy + width):
        obs[:, offset + 4:offset + 7] = 1
    obs[:, enemy + 1] = .48
    obs[0, enemy + 1] = .32
    obs[:, enemy + width + 1] = .42
    obs[0, enemy + width + 1] = .71
    obs[1:, enemy + width] = 1
    records = {}
    for lost in (False, True):
        task = StrictPeelCoverTask(obs, read(P2 / "contract_D0.json"), peel_id=0)
        after = obs.copy()
        # Both cases are safe. No tracked target loses vitality. The actors target slot 1.
        after[0, enemy + 1] = .71
        if lost:
            after[:, enemy:enemy + width] = 0
        for _ in range(3):
            _, done, info = task.advance(after, np.array([2, 7, 7, 7, 7]))
            if done:
                break
        records["one_disappears" if lost else "both_visible"] = info
    return records

def journal(root, phases):
    # In these two runs the driver alternates training and dev in this exact order.
    # Hash only the completed prefix of each live journal, ignoring final tests.
    groups = [Counter() for _ in range(2 * len(phases))]
    files = list(root.glob("native/*/worker_*.steps"))
    check(len(files) == 16, "expected one set of 16 worker journals")
    for file in files:
        h = hashlib.sha256()
        with file.open("rb") as stream:
            prefix = itertools.takewhile(lambda row: not row.startswith(b"test_eval "), stream)
            count = 0
            for i, (dev, rows) in enumerate(itertools.groupby(prefix, lambda row: row.startswith(b"dev_eval "))):
                check(i < len(groups) and dev == bool(i % 2), file)
                count += 1
                for line in rows:
                    h.update(line)
                    col, status = line.decode().split()
                    check(col in {"pre_option", "combat", "skill_train", "demo", "dev_eval"} and status == "ok", file)
                    groups[i][col] += 1
            check(count == len(groups), file)
        SOURCES[str(file.relative_to(PAPER)) + "#before_test_eval"] = h.hexdigest()
    return {k: groups[2*i] + groups[2*i+1] for i, k in enumerate(phases)}


def budgets():
    p2 = journal(P2, ["parent", "fixed", "revised", "random"])
    expected = read(P2 / "p2_summary.json")["native_steps"]
    check(sum(p2.values(), Counter()) == Counter(expected), "P2 native total")
    p3 = journal(P3, ["shared"] + [b + str(r) for b in BRANCHES for r in (2, 3)])
    totals = {}
    for b in BRANCHES:
        cost = p3["shared"] + p3[b + "2"] + p3[b + "3"]
        totals[b] = dict(cost, train=sum(cost.values()) - cost["dev_eval"],
                         train_and_measure=sum(cost.values()))
    return dict(p2_journal=p2, p2_train_by_phase={k: sum(v.values()) - v["dev_eval"]
                 for k, v in p2.items()}, p3_journal=p3, p3_including_shared=totals)


def executable(p):
    return {k: v for k, v in p.items() if k != "rationale"}


def card(path):
    c = read(path)
    detail = {}
    for layout, row in c["by_layout"].items():
        n, trig = row["n"], row["regroup_triggered"]
        off, on = (round(row[k] * n) for k in ("wr_without_regroup", "wr_with_regroup"))
        check(on - off == row["saved"] - row["lost"], path)
        detail[layout] = dict(row, off_wins=off, on_wins=on,
                              local_count=round(row["regroup_local_success_rate"] * trig))
    return dict(**detail, specialist=c["specialist_probe"],
                off=sum(d["off_wins"] for d in detail.values()),
                on=sum(d["on_wins"] for d in detail.values()))


def trajectory():
    seals = read(P3 / "sealed_blind_hashes.json")
    dev = validate_panel(read(P3 / "panels/p3_dev_measure_120.json"))
    check(dev["sha256"] == seals["dev_sha"], "development panel")
    spec_counts = Counter()
    for case in dev["cases"]:
        xy = np.asarray(case_to_spec(case)["ally_start_positions"])
        spread = np.linalg.norm(xy[:, None] - xy[None, :], axis=-1).max() > 5.0
        dist = np.linalg.norm(xy - np.clip(xy.mean(0), [3, 4], [8, 28]), axis=1).max()
        if spread:
            spec_counts["below7" if dist < 7 else "above12" if dist > 12 else "7_to_12"] += 1
    bc = read(P3 / "shared/dsl_bc/bc_log.json")
    cards = {"shared": card(P3 / "shared/card_C1.json")}
    plans = {"initial": executable(read(P3 / "init_P0_D0.json")["plan"]),
             "F00_end": executable(read(P3 / "F00_end_replan_plan.json"))}
    contracts = {}
    for b in BRANCHES:
        folder = P3 / "branches" / b
        for r in [2, 3]:
            rec = read(folder / f"round{r}_P_D.json")
            key = f"{b}_r{r}"
            plans[key] = executable(rec["P"])
            contracts[key] = {k: v for k, v in rec["D"].items() if k != "hypothesis"}
            cards[key] = card(folder / f"card_r{r}.json")
        if b in ("F10", "F11"):
            plans[b + "_final"] = executable(read(folder / "final_plan.json"))
    checkpoints = {str(f.relative_to(P3)): sha(f.read_bytes()) for d in ("shared", "branches")
                   for f in (P3 / d).rglob("model_final.pt")}
    return dict(cards_from_aggregates=cards, plans=plans, contracts=contracts,
                spread_from_nominal_positions_only=spec_counts, panel_hashes=seals,
                checkpoint_hashes=checkpoints, teacher_wr_on_demos=bc["teacher_wr"],
                n_demos=bc["n_demos"])


def completed_blind(cost):
    # No per-branch peeking. Treat 6v6 as a separate secondary family.
    names = (*BRANCHES, "F00_end_replan", "llm_only_dsl")
    required = [P3 / "P3_REPORT.md", P3 / "p3_summary.json"]
    required.extend(P3 / "blind_evals" / f"{prefix}__{k}.json"
                    for prefix in ("blind300", "blind6v6") for k in names)
    check(all(f.is_file() and f.stat().st_size for f in required), "P3 is incomplete. No blind outcomes loaded.")
    summary = read(P3 / "p3_summary.json")
    for k in BRANCHES:
        check(summary["branch_ledger"][k]["total_train_steps"] == cost[k]["train"], k)
    seals = read(P3 / "sealed_blind_hashes.json")
    rows = {}
    for key, prefix, file in (("blind_300", "blind300__", "final_blind_test_300"),
                              ("blind_6v6", "blind6v6__", "blind_ood_6v6_150")):
        panel = validate_panel(read(P3 / "panels" / (file + ".json")))
        check(panel["sha256"] == seals[key + "_sha"], key)
        check((panel["n_episodes"], panel["n_units"]) ==
              ((300, 5) if key == "blind_300" else (150, 6)), key)
        results = evaluate_files(P3 / "blind_evals", panel, names, prefix)
        steps = {}
        for k, v in results.items():
            check(v["wins"] == summary[key][k]["wins"] and v["n"] == summary[key][k]["n"], k)
            check(all(e["ep_len"] == e["planner_telemetry"]["step_count"] for e in v["episodes"]), k)
            steps[k] = sum(e["ep_len"] for e in v["episodes"])
            if key == "blind_300":
                check(v["steps"]["test_eval"] == steps[k], k)
        if key == "blind_300":
            check(summary["total_native_5v5"]["test_eval"] == sum(steps.values()), key)
        controls = ["F00", "F10", "F01", "F00_end_replan"]
        comp = {k: contrast(results[k], results["F11"]) for k in controls + ["llm_only_dsl"]}
        adj = 0
        for i, k in enumerate(sorted(controls, key=lambda s: comp[s]["p_value"])):
            adj = min(1., max(adj, (len(controls)-i) * comp[k]["p_value"]))
            comp[k]["holm"] = adj
        changes = sum(a["planner_telemetry"]["actions_sha256"] != b["planner_telemetry"]["actions_sha256"]
                      for a, b in zip(results["F00"]["episodes"], results["F00_end_replan"]["episodes"]))
        rows[key] = dict(contrasts_to_F11=comp, interaction=interaction([results[k] for k in BRANCHES]),
                         episode_steps=steps, same_plan_changed_actions=changes,
                         same_plan_check=contrast(results["F00"], results["F00_end_replan"]),
                         wins={k: v["wins"] for k, v in results.items()})
    return rows


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--completed-blind", action="store_true")
    args = ap.parse_args()
    report = dict(receipts=calls(), lineage=check_lineage(), p1=first_stage(), p2=role_stage(),
                  synthetic_visibility_test=visibility_test(), cost=budgets(), p3_dev=trajectory())
    if args.completed_blind:
        report["p3_blind"] = completed_blind(report["cost"]["p3_including_shared"])
    for f in ["coev_v5_loop/p3_closed_loop.py", "coev_v5_loop/p2_multirole.py",
              "coev_v5/llm_driver.py", "coev_v5/protocol_v5.py", "protocol.py", "vec_env.py"]:
        SOURCES[f] = sha((PAPER / f).read_bytes())
    report["source_sha256"] = SOURCES
    target = HERE / ("audit_completed.json" if args.completed_blind else "audit.json")
    save_json(target, report)
    print("Wrote", target, "using", len(SOURCES), "source digests")


if __name__ == "__main__":
    main()
