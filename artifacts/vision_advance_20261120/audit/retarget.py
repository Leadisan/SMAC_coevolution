"""Measure the first changed ranged order on a matched no-retreat game prefix."""
import gzip
import json
from collections import Counter
from pathlib import Path


HERE = Path(__file__).resolve().parent
EVAL = HERE.parent / "eval"


def read_trace(root, arm, scene):
    folder = root / "games" / "R" / arm / f"{scene:03}"
    attempt = json.loads((folder / "completion.json").read_text())["attempt"]
    with gzip.open(folder / str(attempt) / "trace.jsonl.gz", "rt") as stream:
        return [json.loads(line) for line in stream]


def hp(row, actors):
    return sum(sum(row["allies"][actor][2:4]) for actor in actors if actor in row["allies"])


def shot(row, following, actor):
    if actor not in following["allies"]:
        return None
    return following["allies"][actor][4] > max(0, row["allies"][actor][4] - 8) + .25


def review():
    pairs = json.loads((EVAL / "plain/pairs.json").read_text())["advance_plain_to_advance"]
    totals = Counter()
    cases = []
    for pair in pairs:
        step = pair["actual_first_divergence"]
        if step is None:
            continue
        i = step - 1
        plain = read_trace(EVAL / "plain", "advance_plain", pair["scene"])
        cover = read_trace(EVAL, "advance", pair["scene"])
        assert all(a["actions"] == b["actions"] for a, b in zip(plain[:i], cover[:i]))
        a, b = plain[i], cover[i]
        assert (a["before"], a["masks"], a["p0"]) == (b["before"], b["masks"], b["p0"])
        ev = b["tactic"]["visible_evidence"]
        record = dict(seed=pair["seed"], step=step, plain=pair["baseline"], cover=pair["candidate"],
                      changed=[], hurt_fronts=ev["damaged_fronts"])
        for j, (old, new) in enumerate(zip(a["actions"], b["actions"])):
            if old == new:
                continue
            actor = f"u{j}"
            order = ev["unit_orders"][actor]
            before, after = f"e{old - 6}", f"e{new - 6}"
            assert (order["role"] == "ranged" and order["cover_retarget"] and
                    order["ordinary_target"] == before and order["target"] == after and
                    before not in order["cover_candidates"] and after in order["cover_candidates"])
            witnesses = [front for front, threats in ev["threats_by_damaged_front"].items()
                         if after in threats]
            assert witnesses
            old_hp = round(sum(a["visible_enemies"][before][2:4]), 2)
            new_hp = round(sum(b["visible_enemies"][after][2:4]), 2)
            detail = dict(actor=actor, old=before, new=after, old_hp=old_hp, new_hp=new_hp,
                          fronts=sorted(witnesses))
            totals["retargeted_shooters"] += 1
            totals["higher_hp_new_target"] += new_hp > old_hp
            if i+1 < min(len(plain), len(cover)):
                fired = [shot(a, plain[i+1], actor), shot(b, cover[i+1], actor)]
                detail["fired_next_plain_cover"] = fired
                if None not in fired:
                    totals["attributable_shooter_windows"] += 1
                    totals["plain_shots"] += fired[0]
                    totals["cover_shots"] += fired[1]
            record["changed"].append(detail)
        assert record["changed"]
        if i+4 < min(len(plain), len(cover)):
            protected = set().union(*(d["fronts"] for d in record["changed"]))
            delta = round(hp(cover[i+4], protected) - hp(plain[i+4], protected), 2)
            record["threatened_fronts_hp4_delta"] = delta
            totals["front_hp4_up" if delta>0 else "front_hp4_down" if delta<0 else "front_hp4_tied"] += 1
        cases.append(record)
    out = dict(scenes=len(pairs), different_games=len(cases), totals=totals,
               scope="First differing command per identical opening; four-tick HP includes later decisions on each branch. A hidden shooter identity is never inferred.", cases=cases)
    (HERE / "retarget.json").write_text(json.dumps(out, ensure_ascii=False, indent=2)+"\n")
    print(out["different_games"], dict(totals))


if __name__ == "__main__":
    review()
