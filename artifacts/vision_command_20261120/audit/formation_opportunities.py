"""Measure the same front/rear geometry in both arms using only public trace fields."""
from collections import Counter
from math import dist
import json
import sys

from check import EVAL, HERE, SIGHT, fired, game, option, public_threats


def measure(rows):
    counts = Counter()
    seen = set()
    for i, row in enumerate(rows):
        units = row["allies"]
        fronts = [key for key, unit in units.items() if unit[0] == 73]
        backs = [key for key, unit in units.items() if unit[0] in (4, 74)]
        foes = row["visible_enemies"]
        new_foes = set(foes) - seen
        seen.update(foes)
        if not fronts or not backs:
            continue
        counts["mixed_alive_frames"] += 1
        for enemy in new_foes:
            pos = foes[enemy][1]
            observers = {a for a, u in units.items() if dist(u[1], pos) < SIGHT[u[0]]}
            if not observers or not observers.issubset(fronts):
                continue
            counts["zealot_exclusive_first_sights"] += 1
            # Give every sighting the same horizon; stop if that enemy leaves public sight.
            future = rows[i + 1:i + 5]
            if len(future) < 4:
                counts["sight_horizon_censored"] += 1
                continue
            counts["sight_horizon_complete"] += 1
            for later in future:
                if enemy not in later["visible_enemies"]:
                    break
                if any(option(later, a, enemy) and later["allies"][a][4] <= 8 for a in backs):
                    counts["ranged_ready_on_same_enemy_within_four"] += 1
                    break
        threatened = set().union(*(public_threats(row, a) for a in fronts))
        if not threatened:
            continue
        counts["visible_enemy_can_reach_a_zealot_frames"] += 1
        ready_pairs = [(b, e) for b in backs for e in threatened
                       if option(row, b, e) and units[b][4] <= 8]
        if not ready_pairs:
            continue
        counts["ranged_ready_on_front_threat_frames"] += 1
        safe_pairs = [(b, e) for b, e in ready_pairs if not public_threats(row, b)]
        if not safe_pairs:
            continue
        counts["safe_ranged_ready_on_front_threat_frames"] += 1
        if i + 1 < len(rows) and any(row["actions"][int(b[1:])] == 6 + int(e[1:])
                                     and fired(row, rows[i+1], b) for b, e in safe_pairs):
            counts["safe_ranged_shot_on_front_threat_frames"] += 1
    return counts


def compare(arm, splits):
    arms = ["split_muster", arm]
    totals = {a: Counter() for a in arms}
    by_split = {}
    for split in splits:
        batch = {a: Counter() for a in arms}
        size = len(json.loads((EVAL / "manifests" / (split + ".json")).read_text())["episodes"])
        for index in range(1, size + 1):
            for a in arms:
                _, rows = game(split, a, index)
                values = measure(rows)
                batch[a].update(values)
                if values["zealot_exclusive_first_sights"]:
                    batch[a]["episodes_with_zealot_exclusive_first_sight"] += 1
        for a in arms:
            totals[a].update(batch[a])
        by_split[split] = batch
    output = HERE / (arm + "_" + "_".join(splits) + "_geometry.json")
    output.write_text(json.dumps({"scope": "visible threats only; opportunity frames from full rollouts; "
                                  "each sight uses four subsequent frames with continuous sight",
                                  "totals": totals, "by_split": by_split}, indent=2) + "\n")
    print(output.name, json.dumps(totals))


if __name__ == "__main__":
    compare(sys.argv[1], sys.argv[2:])
