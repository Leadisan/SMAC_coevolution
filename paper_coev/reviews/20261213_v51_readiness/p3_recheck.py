"""Replay the sealed s1230 evidence offline and add descriptive paired breakdowns.

Run from RSI-STAR with
CUDA_VISIBLE_DEVICES='' baselines/.venv-marl/bin/python -B paper_coev/reviews/20261213_v51_readiness/p3_recheck.py
Only the sibling p3_recheck.json is written.
"""

import hashlib
import importlib
import json
import os
import re
import sys
from collections import Counter
from pathlib import Path

import numpy as np

os.environ["CUDA_VISIBLE_DEVICES"] = ""
HERE = Path(__file__).resolve().parent
PAPER = HERE.parents[1]
sys.path.insert(0, str(PAPER.parent))
OLD = HERE.parent / "20261213_v5_causal_audit"
PINS = {
    "audit.py": "800a56cdf2e65274ca873939682ce448106de9f436e1f593585219d6546f0b9c",
    "audit_completed.json": "4f78042b0ff9cd44186c625d2012957c21d311e507b9a14034cdb40f670b5a38",
}


def checksum(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def check(ok, label):
    if not ok:
        raise ValueError(str(label))


def replay():
    """Recreate the old report from its pure functions. Never call its file-writing main."""
    for file, expected in PINS.items():
        check(checksum(OLD / file) == expected, file)
    audit = importlib.import_module("paper_coev.reviews.20261213_v5_causal_audit.audit")
    check(Path(audit.__file__).resolve() == OLD / "audit.py", "incorrect audit module")
    audit.SOURCES.clear()
    report = {
        "receipts": audit.calls(),
        "lineage": audit.check_lineage(),
        "p1": audit.first_stage(),
        "p2": audit.role_stage(),
        "synthetic_visibility_test": audit.visibility_test(),
        "cost": audit.budgets(),
        "p3_dev": audit.trajectory(),
    }
    report["p3_blind"] = audit.completed_blind(report["cost"]["p3_including_shared"])
    for name in (
        "coev_v5_loop/p3_closed_loop.py",
        "coev_v5_loop/p2_multirole.py",
        "coev_v5/llm_driver.py",
        "coev_v5/protocol_v5.py",
        "protocol.py",
        "vec_env.py",
    ):
        audit.SOURCES[name] = checksum(PAPER / name)
    report["source_sha256"] = dict(audit.SOURCES)
    saved = json.loads((OLD / "audit_completed.json").read_text())
    check(len(audit.SOURCES) == 183, "source count")
    check(len(report["p3_dev"]["checkpoint_hashes"]) == 15, "checkpoint count")
    # JSON round trip normalizes Counter keys (including numeric histogram bins).
    actual = json.loads(json.dumps(report, allow_nan=False))
    check(actual.keys() == saved.keys(), "report fields")
    for key in saved:
        check(actual[key] == saved[key], f"audit replay differs in {key}")
    return audit, saved


def ledger(audit, saved, summary):
    from paper_coev.coev_v5.ledger_env import COLUMNS, read_journal

    paths = sorted(audit.P3.glob("native/*/worker_*.steps"))
    check(len(paths) == 16, "worker count")
    total = sum((read_journal(p) for p in paths), Counter())
    check(dict(total) == summary["total_native_5v5"], "native 5v5 totals")
    phases = saved["cost"]["p3_journal"]
    before = sum(map(Counter, phases.values()), Counter())
    check(
        before + Counter(test_eval=sum(saved["p3_blind"]["blind_300"]["episode_steps"].values()))
        == total,
        "native 5v5 tests",
    )
    for branch in audit.BRANCHES:
        record = summary["branch_ledger"][branch]
        extra = Counter(phases[branch + "2"]) + Counter(phases[branch + "3"])
        check(all(record[k] == extra[k] for k in COLUMNS), branch)
        check(
            record["shared_train_steps"]
            == sum(phases["shared"].values()) - phases["shared"]["dev_eval"],
            "shared train steps",
        )
    by_round = {}
    for branch in ("F10", "F11"):
        steps = phases["shared"]["combat"]
        for rnd in (2, 3):
            folder = audit.P3 / "branches" / branch / f"combat_r{rnd}"
            meta = json.loads((folder / "train_log.json").read_text())["meta"]
            parent = audit.P3 / "shared/combat_r1" if rnd == 2 else folder.parent / "combat_r2"
            check(Path(meta["init_ckpt"]) == parent / "model_final.pt", folder)
            check(meta["env_steps_trained"] == phases[branch + str(rnd)]["combat"], folder)
            steps += meta["env_steps_trained"]
            by_round[f"{branch}_R{rnd}"] = {
                "cumulative_combat_steps": steps,
                "train_log_sha256": checksum(folder / "train_log.json"),
            }
    return {
        "combat_lineage": by_round,
        "native_5v5": total,
        "per_branch_including_shared": saved["cost"]["p3_including_shared"],
        "full_worker_sha256": {str(p.relative_to(audit.P3)): checksum(p) for p in paths},
        "note": "6v6 has episode lengths and telemetry only. No 6v6 native journal was recorded.",
    }


def check_plans(audit, saved, summary):
    plans = summary["final_plans"]
    check(
        plans["F00"] == plans["F01"] == audit.read(audit.P3 / "init_P0_D0.json")["plan"], "frozen plans"
    )
    check(
        audit.executable(plans["F00_end_replan"]) == audit.executable(plans["F00"]),
        "end replan equivalence",
    )
    check(
        plans["F00_end_replan"] == audit.read(audit.P3 / "F00_end_replan_plan.json"), "end replan output"
    )
    for label in ("F10", "F11"):
        check(plans[label] == audit.read(audit.P3 / "branches" / label / "final_plan.json"), label)
    contracts = saved["p3_dev"]["contracts"]
    focus = {k: v["combat_focus_regime"] for k, v in contracts.items()}
    check(focus["F11_r2"] == focus["F11_r3"] == "weak_ranged_bal", "F11 curriculum")
    calls = saved["receipts"]["audited_calls"][audit.P3.name]
    check(calls == {summary["model"]: 11}, "P3 model")
    return {
        "model_calls": calls,
        "combat_focus_regime": focus,
        "deployment": {k: audit.executable(v) for k, v in plans.items()},
        "note": "F11 general slot uses R2. Both R2 and the R3 specialist used weak_ranged_bal. "
        "The slots encode deployment roles, not unbiased versus biased curricula.",
    }


def routes(label, episodes, plan):
    """Check actual successors and available evidence for the distance gate."""
    triggers, specialists, initial = [], [], []
    local_success = 0
    for e in episodes:
        t = e["planner_telemetry"]
        op, beats, rec = e["opening_regime"], t["skill_beats"], t["option_result"]
        tag = (label, e["ep_idx"])
        check(op == t["opening_regime"] and sum(beats.values()) == e["ep_len"], tag)
        check(all(type(v) is int and v >= 0 for v in beats.values()), tag)
        use_sp = plan["use_specialist_on_weak"] and (
            op["melee_bucket"] != "melee_heavy" or op["rare_count"] >= 1
        )
        check((beats["specialist"] > 0) == use_sp and (beats["combat"] > 0) != use_sp, tag)
        on = beats["regroup"] > 0
        check(on == (rec is not None), tag)
        if on:
            check(plan["regroup_on_" + op["spawn_layout"]], tag)
            check(7 <= rec["initial"]["max_distance"] <= plan["regroup_max_dist"], tag)
            check(rec["skill_steps"] == beats["regroup"], tag)
            local_success += int(rec["skill_success"])
        triggers.append(on)
        specialists.append(beats["specialist"] > 0)
        initial.append(rec["initial"] if on else None)
    counts = {
        "regroup": sum(triggers),
        "local_success": local_success,
        "specialist": sum(specialists),
        "general": len(episodes) - sum(specialists),
    }
    return triggers, specialists, initial, counts


def breakdown(audit, ev, a, b, indices):
    """All paired counts are A minus B. Subgroups are descriptive only."""
    check(indices, (a, b, "empty subset"))
    first, second = ([ev[k]["episodes"][i] for i in indices] for k in (a, b))
    stats = audit.contrast({"episodes": second}, {"episodes": first})
    row = {
        "n": stats["n"],
        "wins": {a: stats["wins_b"], b: stats["wins_a"]},
        "saved": stats["saved"],
        "lost": stats["lost"],
        "net": stats["net"],
        "delta_pp": stats["delta_pp"],
        "exact_mcnemar_unadjusted": stats["p_value"],
    }
    if len(indices) == ev[a]["n"]:
        delta = np.array([int(x["won"]) - int(y["won"]) for x, y in zip(first, second, strict=True)])
        rng = np.random.default_rng(20261213)
        draws = np.concatenate([rng.choice(delta, (1000, len(delta))).mean(1) for _ in range(50)])
        row["paired_percentile95_pp"] = np.percentile(100 * draws, [2.5, 97.5]).tolist()
        row["bootstrap"] = {"seed": 20261213, "draws": len(draws), "unit": "opening"}
    return row


def panel_report(audit, summary, stem, prefix):
    panel = audit.read(audit.P3 / "panels" / (stem + ".json"))
    plans = summary["final_plans"]
    ev = audit.evaluate_files(audit.P3 / "blind_evals", panel, [*plans, "llm_only_dsl"], prefix)
    n = panel["n_episodes"]
    check(len({e["initial_state_hash"] for e in ev["F00"]["episodes"]}) == n, stem)
    for k, result in ev.items():
        for i, e in enumerate(result["episodes"]):
            check(i == e["ep_idx"] and e["strict_restart"] is True, (k, i))
            check(re.fullmatch("[a-f0-9]{64}", e["planner_telemetry"]["actions_sha256"]), (k, i))
    check(ev["F00"]["episodes"] == ev["F00_end_replan"]["episodes"], "end replan episodes")
    logs = {k: routes(k, ev[k]["episodes"], plan) for k, plan in plans.items()}
    check(logs["F00"][2] == logs["F01"][2], "regroup initial records")
    rg, sp = logs["F00"][0], logs["F11"][1]
    layout = [e["opening_regime"]["spawn_layout"] for e in ev["F00"]["episodes"]]
    groups = {"all": list(range(n))}
    for flag, name in ((False, "general"), (True, "specialist")):
        ids = [i for i in range(n) if sp[i] == flag]
        groups["F11_" + name] = ids
        for category in ("compact", "spread"):
            groups[f"{category}_F11_{name}"] = [i for i in ids if layout[i] == category]
    for flag, name in ((False, "off"), (True, "on")):
        groups["F00_regroup_" + name] = [i for i in range(n) if rg[i] == flag]
    contrasts = {}
    for a, b in (
        ("F11", "F10"),
        ("F10", "F00"),
        ("F01", "F00"),
        ("F10", "llm_only_dsl"),
        ("F11", "llm_only_dsl"),
    ):
        contrasts[f"{a}_minus_{b}"] = {
            k: breakdown(audit, ev, a, b, ids)
            for k, ids in groups.items()
            if k == "all" or (a, b) == ("F11", "F10") or (b == "F00" and k.startswith("F00_"))
        }
    return {
        "n": n,
        "panel_sha256": panel["sha256"],
        "F00_end_replan_identical_episodes": n,
        "F00_F01_same_regroup_initial_records": True,
        "routes": {k: v[3] for k, v in logs.items()},
        "paired": contrasts,
    }


def main():
    audit, saved = replay()
    summary = audit.read(audit.P3 / "p3_summary.json")
    output = {
        "scope": "Post-hoc description of one training seed. Neither subgroup differences nor "
        "unadjusted p-values identify causal effects of routing or training budgets. "
        "Initial distances are available only for triggered cases. No plans selected.",
        "seed": summary["seed"],
        "verified": {
            "original_report_reproduced": True,
            "source_digests": len(audit.SOURCES),
            "checkpoint_digests": len(saved["p3_dev"]["checkpoint_hashes"]),
            "pinned_sha256": PINS,
            "recheck_script_sha256": checksum(Path(__file__)),
        },
        "ledger": ledger(audit, saved, summary),
        "plans": check_plans(audit, saved, summary),
        "original_blind_stats": saved["p3_blind"],
        "blind_300": panel_report(audit, summary, "final_blind_test_300", "blind300__"),
        "blind_6v6": panel_report(audit, summary, "blind_ood_6v6_150", "blind6v6__"),
    }
    target = HERE / "p3_recheck.json"
    audit.save_json(target, output)
    print(
        f"Reproduced {len(saved['source_sha256'])} source digests, checked 4 training logs and wrote {target}"
    )


if __name__ == "__main__":
    main()
