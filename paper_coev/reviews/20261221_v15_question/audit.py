"""Read archived V15-G episode logs. No simulation, training, or policy selection."""
from collections import Counter
from hashlib import sha256
import json
from pathlib import Path
from statistics import median


HERE = Path(__file__).resolve().parent
RUN = HERE.parents[1] / "runs" / "bicoskill_v15_gpt"
BASE = "k0_reactive_180k"
FULL = "bicoskill_v15_full"
FIXED = "decoupled"
F = ["reached_F1_cohesive_contact", "reached_F2_sync_volley", "reached_F3_mid_positive_trade"]
PANELS = {"blind_in_dist_300": 300, "blind_zeroshot_6v6_150": 150}


def read(path, digest=None):
    data = path.read_bytes()
    if digest is not None and sha256(data).hexdigest() != digest:
        raise ValueError(f"Hash mismatch for {path}")
    return json.loads(data)


def summarize(rows):
    out = Counter()
    for row in rows:
        tel = row["planner_telemetry"]
        f1, f2, f3 = (tel["funnel"][k] for k in F)
        win = bool(row["won"])
        out.update(dict(n=1, F1=f1, F2=f2, F3=f3, won=win, F2_without_F1=f2 and not f1,
                        F3_without_F1=f3 and not f1, F3_without_F2=f3 and not f2,
                        won_without_F1=win and not f1, lost_with_all=f1 and f2 and f3 and not win))
    return dict(out)


def triggers(rows):
    totals = Counter()
    for e, plan in rows:
        tel = e["planner_telemetry"]
        counts = tel["rule_step_counts"]
        assert sum(counts.values()) == e["ep_len"] == tel["total_episode_steps"]
        rules = plan["program"]["tactical_rules"]
        pre = [r["rule_id"] for r in rules if r["when"]["phase"] == "pre_contact"]
        dt = tel["funnel"]["first_death_step"]
        fb = counts.get("_fallback", 0)
        called = {plan["skill_to_slot"][k] for k, n in tel["skill_step_counts"].items() if n}
        totals.update(dict(n=1, steps=e["ep_len"], fallback_steps=fb, fallback_episodes=fb > 0,
                           precontact_rule_episodes=any(counts.get(r, 0) for r in pre),
                           all_caps_5=all(r["when"]["max_alive_allies"] == 5 for r in rules),
                           fallback_equals_predeath=fb == (e["ep_len"] if dt is None else dt),
                           first_new_head=3 in called, any_new_head=any(k >= 3 for k in called)))
    return dict(totals)


def main():
    verification = read(HERE.parent / "20261220_v15" / "verification.json")
    seal = read(RUN / "sealed.json", verification["sealed_sha"])
    results = {}
    for panel, size in PANELS.items():
        buckets = {k: [] for k in (BASE, FULL, FIXED)}
        per_seed = {}
        shared_ids = None
        for s in ("8100", "8200", "8300"):
            d = RUN / f"seed_{s}"
            lock = read(d / "test_lock.json", seal["lock_sha"][s])
            per_seed[s] = {}
            for arm in buckets:
                file = d / "blind" / panel / (lock["src_map"][arm] + ".json")
                batch = read(file, verification["sha256"][str(file.relative_to(RUN))])
                assert batch["panel_sha256"] == lock["panels"][panel]
                assert batch["lock_sha256"] == seal["lock_sha"][s]
                eps = batch["episodes"]
                assert len(eps) == size and batch["wins"] == sum(e["won"] for e in eps)
                ids = [(e["seed"], e["case_id"], e["initial_state_hash"]) for e in eps]
                assert len(set(ids)) == size and all(e["strict_restart"] for e in eps)
                if shared_ids is None:
                    shared_ids = ids
                assert ids == shared_ids
                plan = lock["plans"][arm]
                group = [(e, plan) for e in eps]
                per_seed[s][arm] = triggers(group)
                buckets[arm].extend(group)
        section = {"triggers_by_seed": per_seed, "arms": {}}
        for arm, rows in buckets.items():
            all_eps = [e for e, _ in rows]
            lengths = [e["ep_len"] for e in all_eps]
            item = {"triggers": triggers(rows), "median_steps": median(lengths),
                    "longer_than_55": sum(x > 55 for x in lengths), "all": summarize(all_eps)}
            for kind in ("compact", "spread"):
                selected = [e for e in all_eps if e["planner_telemetry"]["opening_cell"].startswith(kind)]
                item[kind] = summarize(selected)
            assert item["compact"]["n"] + item["spread"]["n"] == len(rows)
            section["arms"][arm] = item
        for pairs in zip(*buckets.values()):
            assert len({e["planner_telemetry"]["opening_cell"] for e, _ in pairs}) == 1
        results[panel] = section
    print(json.dumps(results, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
