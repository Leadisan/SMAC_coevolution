"""Paired four-cell summary tables for work order #L-6 (Terran / Zerg), development splits only.

  l6_tables.py terran   CAND_TAG BASE_TAG SPLIT [SPLIT ...]
  l6_tables.py zerg     CAND_TAG BASE_TAG SPLIT [SPLIT ...]

Each SPLIT names a development split whose games both arms have played. Prints, per split and pooled over
all given splits, the overall win rate of both arms and the four cells (compact/spread opening x with/without
the race's key support unit), plus same-opening paired rescued / lost / net and the exact McNemar p.
"""
import json
import math
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
KEY = {"terran": "Medivac", "zerg": "Baneling"}
CELLS = [("集中·无", True, False), ("集中·有", True, True), ("分散·无", False, False), ("分散·有", False, True)]


def load(split, tag):
    d = HERE / "runs" / split / tag
    return {int(p.parent.name): json.loads(p.read_text()) for p in sorted(d.glob("[0-9][0-9][0-9][0-9]/result.json"))}


def wilson(w, n, z=1.959963984540054):
    if n == 0:
        return (0.0, 1.0)
    p, denom = w / n, 1.0 + z * z / n
    center = (p + z * z / (2 * n)) / denom
    half = z * math.sqrt((p * (1 - p) + z * z / (4 * n)) / n) / denom
    return (center - half, center + half)


def mcnemar(b, c):
    n = b + c
    if n == 0:
        return 1.0
    return min(1.0, 2.0 * sum(math.comb(n, i) for i in range(min(b, c) + 1)) / 2 ** n)


def in_cell(r, compact, has):
    return r["compact"] == compact and (r["init_roster"].get(KEY[r["race"]], 0) > 0) == has


def line(label, cand, base, idx, unit):
    n = len(idx)
    cw = sum(cand[i]["outcome"] == "win" for i in idx)
    bw = sum(base[i]["outcome"] == "win" for i in idx)
    resc = sum(cand[i]["outcome"] == "win" and base[i]["outcome"] != "win" for i in idx)
    lost = sum(cand[i]["outcome"] != "win" and base[i]["outcome"] == "win" for i in idx)
    lo, hi = wilson(cw, n)
    cells = []
    for name, compact, has in CELLS:
        sub = [i for i in idx if in_cell(cand[i], compact, has)]
        w = sum(cand[i]["outcome"] == "win" for i in sub)
        cells.append(f"{name} {w:3d}/{len(sub):<3d} ({100 * w / max(1, len(sub)):5.1f}%)")
    print(f"  {label:<22s} {cw:3d}/{n:<3d} ({100 * cw / max(1, n):5.2f}%, CI {100 * lo:.1f}-{100 * hi:.1f}) | "
          + " | ".join(cells) + f" | 配对 +{resc} -{lost} 净{resc - lost:+d} p={mcnemar(resc, lost):.4f} (现役 {bw}/{n})")
    return cw, n, resc, lost


def cell_pairs(cand, base, idx, unit):
    for name, compact, has in CELLS:
        sub = [i for i in idx if in_cell(cand[i], compact, has)]
        cw = sum(cand[i]["outcome"] == "win" for i in sub)
        bw = sum(base[i]["outcome"] == "win" for i in sub)
        resc = sum(cand[i]["outcome"] == "win" and base[i]["outcome"] != "win" for i in sub)
        lost = sum(cand[i]["outcome"] != "win" and base[i]["outcome"] == "win" for i in sub)
        print(f"    {name}{unit:<8s} n={len(sub):<3d} 现役 {bw:3d} ({100 * bw / max(1, len(sub)):5.1f}%) -> 候选 {cw:3d} ({100 * cw / max(1, len(sub)):5.1f}%) | "
              f"救 {resc:2d} 丢 {lost:2d} 净 {resc - lost:+3d} p={mcnemar(resc, lost):.4f}")


def main():
    if sys.argv[1] == "scan":
        scan(sys.argv[2], sys.argv[3], sys.argv[4], sys.argv[5:])
        return
    race, cand_tag, base_tag, *splits = sys.argv[1:]
    unit = "医疗机" if race == "terran" else "爆虫"
    pooled_c, pooled_b, pooled_idx = {}, {}, {}
    print(f"## {race} · 候选 `{cand_tag}` 对 现役 `{base_tag}`（同开局配对；格 = 开局形态 × 有无{unit}）")
    for split in splits:
        cand, base = load(split, cand_tag), load(split, base_tag)
        idx = sorted(set(cand) & set(base))
        print(f"=== {split}（{len(idx)} 局）")
        line("候选", cand, base, idx, unit)
        cell_pairs(cand, base, idx, unit)
        for i in idx:
            pooled_idx[len(pooled_idx)] = None
            pooled_c[f"{split}:{i}"], pooled_b[f"{split}:{i}"] = cand[i], base[i]
    keys = sorted(pooled_c)
    cand, base, idx = pooled_c, pooled_b, keys
    print(f"=== 合并 {len(idx)} 局（{' + '.join(splits)}）")
    line("候选", cand, base, idx, unit)
    line("现役", base, base, idx, unit)
    cell_pairs(cand, base, idx, unit)



def scan(race, split, base_tag, cand_tags):
    """One row per arm on a single split: overall, compact, spread, four cells, paired vs the base arm."""
    unit = "医疗机" if race == "terran" else "爆虫"
    base = load(split, base_tag)
    names = [base_tag] + cand_tags
    arms = {t: load(split, t) for t in names}
    idx = sorted(set().union(*[set(a) for a in arms.values()]))
    print(f"## {race} · {split} 扫参（{len(idx)} 局，逐局结果重算；格 = 开局形态 × 有无{unit}）")
    head = f"{'arm':<28s} {'胜率':<18s} {'集中':<12s} {'分散':<12s} {'集中·无':<12s} {'集中·有':<12s} {'分散·无':<12s} {'分散·有':<12s} 配对 救/丢/净/p（对 {base_tag}）"
    print(head)
    for t in names:
        a = arms[t]
        common = [i for i in idx if i in base]
        n = len(common)
        w = sum(a[i]["outcome"] == "win" for i in common)
        parts = []
        for compact in (True, False):
            sub = [i for i in common if a[i]["compact"] == compact]
            parts.append(f"{sum(a[i]['outcome'] == 'win' for i in sub):3d}/{len(sub):<3d}")
        cells = []
        for compact in (True, False):
            for has in (False, True):
                sub = [i for i in common if in_cell(a[i], compact, has)]
                cells.append(f"{sum(a[i]['outcome'] == 'win' for i in sub):3d}/{len(sub):<3d}")
        resc = sum(a[i]["outcome"] == "win" and base[i]["outcome"] != "win" for i in common)
        lost = sum(a[i]["outcome"] != "win" and base[i]["outcome"] == "win" for i in common)
        pair = "—" if t == base_tag else f"+{resc}/-{lost}/{resc - lost:+d}/{mcnemar(resc, lost):.3f}"
        print(f"{t:<28s} {w:3d}/{n:<3d} ({100 * w / max(1, n):4.1f}%) " + " ".join(f"{p:<12s}" for p in parts) + " ".join(f"{c:<12s}" for c in cells) + pair)

if __name__ == "__main__":
    main()
