"""Read-only check of completed run data. No imports from training or scoring code."""
import csv
import hashlib
import json
import math
from collections import Counter
from copy import deepcopy
from pathlib import Path

OUT = Path(__file__).resolve().parent
RUN = OUT.parents[1] / "runs" / "bicoskill_v9_1m_s2100"
MAIN = "blind_300"
SEEDS = ("2100", "2200", "2300")
ARMS = ("full", "decoupled", "precommit")
SLOTS = ("new_1", "new_2", "new_3")


def read(path):
    return json.loads(path.read_text(encoding="utf8"))


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def paired_p(gained, lost):
    n = gained + lost
    return min(1., sum(math.comb(n, i) for i in range(min(gained, lost) + 1)) * 2 / 2**n)


def grouped_p(diffs):
    # Sum independent Binomial(m, .5) sign counts for the 3 possible nonzero sizes.
    counts = Counter(map(abs, diffs))
    dist = {0: 1}
    for w in range(1, 4):
        m = counts[w]
        nxt = Counter()
        for k in range(m + 1):
            for val, frequency in dist.items():
                nxt[val + (2*k - m)*w] += frequency * math.comb(m, k)
        dist = nxt
    return sum(f for v, f in dist.items() if abs(v) >= abs(sum(diffs))) / sum(dist.values())


def validate_deployments(seed, plans):
    decisions = (RUN if seed == SEEDS[0] else RUN / "replicas" / ("s" + seed)) / "decisions"
    for arm in ARMS:
        meta = read(decisions / (arm + "_final.json"))["meta"]
        parent = deepcopy(plans[arm])
        program = parent["program"]
        for a in [program["default_fallback"]] + [x for r in program["tactical_rules"] for x in r["assignments"]]:
            k = a["skill_id"]
            if k in SLOTS:
                assert meta[k]["admitted"]
                a["skill_id"] = meta[k]["task"]["parent_skill_id"]
        assert parent == plans[arm + "_parent"]
        assert plans[arm + "_default"] == dict(model=parent["model"], program=plans["base"]["program"])


def main():
    if (RUN / "main.exit").read_text().strip() != "0":
        raise SystemExit("Wait for a clean main exit")
    scores = read(RUN / "v9_results.json")
    lock = read(RUN / "test_lock.json")
    assert sha(RUN / "test_lock.json") == scores["test_lock"] == read(RUN / "tests_complete.json")["test_lock_sha"]
    assert len(lock["index"]) == 5
    cached, initial, rows, uses = {}, {}, {}, {}
    for seed in SEEDS:
        validate_deployments(seed, lock["plans"][seed])
    for panel, mapping in lock["index"].items():
        n = 300 if panel == MAIN else 150
        assert set(mapping) == set(SEEDS)
        for seed, arms in mapping.items():
            assert len(arms) == (15 if panel == MAIN else 3)
            for arm, tag in arms.items():
                root = RUN / "jobs" / tag
                if tag not in cached:
                    assert sha(root / "result.json") == scores["test_receipts"][tag]["sha"]
                    cached[tag] = read(root / "result.json")["episodes"]
                episodes = cached[tag]
                assert len(episodes) == n
                ids = [(e["case_id"], e["seed"], e["initial_state_hash"]) for e in episodes]
                assert len(set(x[0] for x in ids)) == n and initial.setdefault(panel, ids) == ids
                wins = 0
                for e in episodes:
                    assert e["strict_restart"] and e["won"] in (0, 1)
                    tel = e["planner_telemetry"]
                    steps = [tel["skill_step_counts"].get(k, 0) for k in SLOTS]
                    key = (panel, seed, arm, e["case_id"])
                    assert key not in rows
                    rows[key] = (e["seed"], e["initial_state_hash"], int(e["won"]), e["ep_len"],
                                 tel["actions_sha256"], sum(steps), tag)
                    uses[key] = steps
                    wins += e["won"]
                assert scores["scores"][panel][seed][arm] == dict(wins=wins, n=n, rate=wins/n)
    assert len(cached) == len(lock["jobs"])
    assert len(rows) == 18900
    unseen = set(rows)
    with (RUN / "paired_outcomes.csv").open(encoding="utf8") as f:
        for r in csv.DictReader(f):
            key = tuple(r[k] for k in ("panel", "seed", "arm", "case_id"))
            unseen.remove(key)
            assert rows[key] == (int(r["sc2_seed"]), r["initial_state_hash"], int(r["won"]), int(r["ep_len"]),
                                 r["actions_sha256"], int(r["new_skill_steps"]), r["source"])
    assert not unseen
    tests = {}
    for panel, cases in initial.items():
        tests[panel] = {}
        for arm in ARMS[1:]:
            by_seed = []
            for seed in SEEDS:
                v = [rows[panel, seed, "full", c][2] - rows[panel, seed, arm, c][2] for c, *_ in cases]
                ref = scores["full_minus"][panel][seed][arm]
                assert [v.count(1), v.count(-1), sum(v)] == [ref["saved"], ref["lost"], ref["net"]]
                assert math.isclose(paired_p(v.count(1), v.count(-1)), ref["p"])
                by_seed.append(v)
            p = grouped_p(list(map(sum, zip(*by_seed))))
            ref = scores["across_seeds"][panel][arm]
            assert math.isclose(p, ref["conditional_sign_flip_p"])
            assert list(map(sum, by_seed)) == ref["seed_net"]
            tests[panel][arm] = p
        minimum = min(tests[panel].values())
        for arm, p in tests[panel].items():
            assert math.isclose(min(1., max(p, 2*minimum)), scores["across_seeds"][panel][arm]["holm_p"])

    detail, gaps, transitions, by_skill = {}, {}, {}, {}
    for seed in SEEDS:
        detail[seed], gaps[seed] = {}, {}
        plans = lock["plans"][seed]
        assert plans["full_r1_latest"]["program"] == plans["full_r1"]["program"]
        assert plans["full_r1_latest"]["model"] == plans["full"]["model"]
        assert plans["full_prior"]["model"] == plans["full"]["model"]
        transitions[seed] = {}
        by_skill[seed] = {}
        for old in ("full_default", "full_r1_latest", "full_prior"):
            pairs = [(rows[MAIN, seed, "full", c][2], rows[MAIN, seed, old, c][2]) for c, *_ in initial[MAIN]]
            moves = Counter(a - b for a, b in pairs)
            transitions[seed][old] = dict(saved=moves[1], lost=moves[-1], net=moves[1]-moves[-1])
            for k, v in transitions[seed][old].items():
                assert scores["full_minus"][MAIN][seed][old][k] == v
        for arm in ARMS:
            rec = Counter()
            for c, *_ in initial[MAIN]:
                default, parent, final = (rows[MAIN, seed, arm + suffix, c] for suffix in ("_default", "_parent", ""))
                assert default[5] == parent[5] == 0
                rec["default"] += default[2]
                rec["parent"] += parent[2]
                rec["final"] += final[2]
                rec["replan_on_parents"] += parent[2] - default[2]
                rec["new_slot"] += final[2] - parent[2]
                rec["saved"] += final[2] > parent[2]
                rec["lost"] += final[2] < parent[2]
                rec["activated"] += final[5] > 0
                rec["changed"] += final[4] != parent[4]
                rec["inactive_action_diff"] += final[5] == 0 and final[4] != parent[4]
                rec["inactive_outcome_diff"] += final[5] == 0 and final[2] != parent[2]
                if arm == "full" and final[5]:
                    label = "+".join(k for k, v in zip(SLOTS, uses[MAIN, seed, arm, c]) if v > 0)
                    group = by_skill[seed].setdefault(label, Counter())
                    group["episodes"] += 1
                    group["changed"] += final[4] != parent[4]
                    group["saved"] += final[2] > parent[2]
                    group["lost"] += final[2] < parent[2]
                for k, v in zip(SLOTS, uses[MAIN, seed, arm, c]):
                    rec[k] += v > 0
            detail[seed][arm] = dict(rec)
        a = detail[seed]["full"]
        for arm in ARMS[1:]:
            b = detail[seed][arm]
            parts = [a[k] - b[k] for k in ("default", "replan_on_parents", "new_slot")]
            assert sum(parts) == a["final"] - b["final"]
            gaps[seed][arm] = [*parts, sum(parts)]
    report = dict(test_jobs=len(cached), physical_test_episodes=sum(map(len, cached.values())),
                  csv_rows=len(rows), lock=scores["test_lock"], tests=tests, detail=detail,
                  full_by_invoked_slots=by_skill, full_vs_earlier_deployment=transitions,
                  path_order=["default", "replan_on_parents", "new_slot", "net"], full_minus=gaps)
    (OUT / "checks.json").write_text(json.dumps(report, indent=2) + "\n", encoding="utf8")
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
