"""Retrospective comparison of frozen V6.1 whole-episode plans, never an online policy."""
from collections import Counter
from hashlib import sha256
from pathlib import Path
from math import comb
import json
import sys

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parents[2]))
from paper_coev.protocol import assert_paired, save_json, validate_panel

ROOT = HERE.parents[1] / "runs/bicoskill_v61_p1p3_s1620"
PLAN = {"BB": "backbone_base", "A": "diag_p1_forced_b0",
        "AB": "diag_p1_forced_b1_melee", "OLD": "p3_old_tactic"}
CAL = {"BB": "base", "A": "p1_xrole/scoped_support_none",
       "AB": "p1_xrole/scoped_support_nearest_melee", "OLD": "p3_old_r2/scoped_target"}


def load(name):
    panel = validate_panel(json.loads((ROOT / "panels" / (name + ".json")).read_text()))
    lock = sha256((ROOT / "test_lock.json").read_bytes()).hexdigest()
    data = {}
    for k, tag in PLAN.items():
        dev = name == "dev_calib_150"
        f = ROOT / (f"dev/calib_{CAL[k]}.json" if dev else f"blind/{name}/{tag}.json")
        d = json.loads(f.read_text())
        assert_paired(data.get("BB", d), d)
        if (not dev and lock != d["lock_sha256"]) or d["panel_sha256"] != panel["sha256"]:
            raise ValueError(f)
        data[k] = d
    rows = []
    for i, c in enumerate(panel["cases"]):
        eps = {k: d["episodes"][i] for k, d in data.items()}
        cells = {e["planner_telemetry"]["opening_cell"] for e in eps.values()}
        if len(cells) != 1 or eps["BB"]["case_id"] != c["case_id"]:
            raise ValueError(c["case_id"])
        rows.append((cells.pop(), {k: int(e["won"]) for k, e in eps.items()}))
    return rows


def overlap(rows):
    patterns = Counter("".join(str(r[k]) for k in PLAN) for r in rows)
    return dict(n=len(rows), wins={k: sum(r[k] for r in rows) for k in PLAN},
                pattern_counts=patterns,
                union_A_AB=sum(max(r["A"], r["AB"]) for r in rows),
                union_BB_A_AB=sum(max(r["BB"], r["A"], r["AB"]) for r in rows),
                union_all=sum(max(r.values()) for r in rows),
                old_only=patterns["0001"], old_cost_vs_AB=sum(r["AB"] > r["OLD"] for r in rows),
                old_gain_vs_AB=sum(r["AB"] < r["OLD"] for r in rows),
                all_three_to_loss=patterns["1110"])


def rule(dev, options):
    # Ordered options break ties by preferring the simpler plan.
    return {c: max(options, key=lambda k: sum(row[k] for cell, row in dev if cell == c))
            for c in sorted({cell for cell, _ in dev})}


def replay(rows, choice):
    diffs = Counter(r[choice[cell]] - r["AB"] for cell, r in rows)
    u, v = diffs[1], diffs[-1]
    p = min(1., 2 * sum(comb(u + v, j) for j in range(min(u, v) + 1)) / 2 ** (u + v))
    return dict(wins=sum(r[choice[cell]] for cell, r in rows), saved_vs_AB=u, lost_vs_AB=v,
                paired_p=p)


def main():
    dev = load("dev_calib_150")
    rules = {"round1": rule(dev, ("BB", "A", "AB")), "including_old": rule(dev, tuple(PLAN))}
    out = dict(warning="Post hoc. Unions use outcomes and cannot be deployed. Rule design is exploratory.",
               pattern_order=list(PLAN), rules_from_calibration=rules, panels={})
    for name in ("dev_calib_150", "blind_300", "ood_roster_150", "blind_6v6_150"):
        data = load(name)
        out["panels"][name] = dict(
            all=overlap([r for _, r in data]),
            by_cell={c: overlap([r for cell, r in data if cell == c]) for c in sorted({cell for cell, _ in data})},
            replay={k: replay(data, choice) for k, choice in rules.items()})
    save_json(HERE / "plan_overlap.json", out)
    print(rules)
    for name, row in out["panels"].items():
        print(name, row["replay"])
    print(out["panels"]["blind_300"]["by_cell"]["spread_balanced"])


if __name__ == "__main__":
    main()
