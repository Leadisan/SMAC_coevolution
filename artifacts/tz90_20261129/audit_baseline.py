"""Deep diagnostic audit of Terran and Zerg baseline runs."""
import argparse
import json
from collections import defaultdict
from pathlib import Path

HERE = Path(__file__).resolve().parent


def load_results(split: str, tag: str):
    d = HERE / "runs" / split / tag
    rows = []
    for p in sorted(d.glob("[0-9][0-9][0-9][0-9]/result.json")):
        rows.append(json.loads(p.read_text(encoding="utf-8")))
    return rows


def pct(w, n):
    return f"{w:3d}/{n:<3d} ({100*w/max(1,n):5.1f}%)"


def audit(split: str, tag: str):
    rows = load_results(split, tag)
    if not rows:
        print(f"No results for {split}/{tag}")
        return
    race = rows[0]["race"]
    n = len(rows)
    wins = [r for r in rows if r["outcome"] == "win"]
    losses = [r for r in rows if r["outcome"] != "win"]
    print(f"=== AUDIT {race.upper()} {split} / {tag}: {pct(len(wins), n)} ===")

    # Breakdown by spawn
    for label, pred in [("compact (<=6)", lambda r: r["compact"]), ("spread (>6)", lambda r: not r["compact"])]:
        sub = [r for r in rows if pred(r)]
        sw = sum(1 for r in sub if r["outcome"] == "win")
        print(f"  {label:18s}: {pct(sw, len(sub))}")

    # Breakdown by key special unit & spawn x special unit
    key_unit = "Medivac" if race == "terran" else "Baneling"
    for has_k in (False, True):
        for comp in (True, False):
            sub = [
                r for r in rows
                if ((r["init_roster"].get(key_unit, 0) > 0) == has_k) and (r["compact"] == comp)
            ]
            sw = sum(1 for r in sub if r["outcome"] == "win")
            lbl = f"{'has_'+key_unit if has_k else 'no_'+key_unit} | {'compact' if comp else 'spread'}"
            print(f"  {lbl:28s}: {pct(sw, len(sub))}")

    # Breakdown by roster counts
    print("  By roster composition (top groups):")
    by_roster = defaultdict(list)
    for r in rows:
        k = tuple(sorted(r["init_roster"].items()))
        by_roster[k].append(r)
    for k, sub in sorted(by_roster.items(), key=lambda kv: -len(kv[1])):
        if len(sub) < 5:
            continue
        sw = sum(1 for r in sub if r["outcome"] == "win")
        rstr = ", ".join(f"{u}:{c}" for u, c in k)
        print(f"    {rstr:38s}: {pct(sw, len(sub))}")

    # Diagnostic averages: Wins vs Losses
    def avg(lst, fn):
        vals = [fn(r) for r in lst if fn(r) is not None]
        return sum(vals) / len(vals) if vals else 0.0

    print("  Execution diagnostics (Wins vs Non-wins):")
    metrics = [
        ("steps", lambda r: r["steps"]),
        ("first_ally_death", lambda r: r["first_ally_death"]),
        ("first_enemy_death", lambda r: r["first_enemy_death"]),
        ("ally_shots", lambda r: r["ally_shots"]),
        ("ready_not_fire", lambda r: r["ready_not_fire"]),
        ("annulus_opps", lambda r: r["annulus_opps"]),
        ("annulus_stop_rate", lambda r: (r["annulus_stops"] / r["annulus_opps"]) if r["annulus_opps"] > 0 else None),
        ("enemy_alive_end", lambda r: r["enemy_alive_end"]),
        ("enemy_hp_left", lambda r: r["enemy_hp_left"]),
    ]
    if race == "terran":
        metrics += [
            ("med_heal_beats (med>0)", lambda r: r["med_heal_beats"] if r["init_roster"].get("Medivac", 0) > 0 else None),
            ("med_idle_wounded (med>0)", lambda r: r["med_idle_with_wounded"] if r["init_roster"].get("Medivac", 0) > 0 else None),
            ("med_hp_healed (med>0)", lambda r: r["med_total_hp_healed"] if r["init_roster"].get("Medivac", 0) > 0 else None),
        ]
    for name, fn in metrics:
        print(f"    {name:28s}: win={avg(wins, fn):6.2f} | loss={avg(losses, fn):6.2f} | all={avg(rows, fn):6.2f}")

    # Close losses count (enemy alive <= 2 or enemy_hp_left <= 80)
    close1 = sum(1 for r in losses if r["enemy_alive_end"] == 1)
    close2 = sum(1 for r in losses if r["enemy_alive_end"] <= 2)
    print(f"  Loss closeness: 1-enemy-left={close1}/{len(losses)}, <=2-enemies-left={close2}/{len(losses)}")
    # Top 10 closest losses
    closest = sorted(losses, key=lambda r: (r["enemy_alive_end"], r["enemy_hp_left"]))[:10]
    print("  10 closest losses (idx, seed, spread, roster, e_alive, e_hp, steps):")
    for r in closest:
        rstr = ",".join(f"{u[0]}{c}" for u, c in sorted(r["init_roster"].items()))
        print(f"    idx={r['index']:03d} seed={r['seed']} spr={r['init_spread']:4.1f} [{rstr}] e_left={r['enemy_alive_end']} e_hp={r['enemy_hp_left']:5.1f} steps={r['steps']}")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--split", required=True)
    ap.add_argument("--tag", default="incumbent")
    args = ap.parse_args()
    audit(args.split, args.tag)
