"""Step-level zero-diff check: compare a run against a reference run on the same split, game by game.

  zero_diff_check.py SPLIT TAG REF_TAG [--count N]

For every game index present in both runs, compares (a) every result field except the arm name and the
optional-artefact hashes, and (b) the decompressed step traces (step, ally/enemy unit states, actions,
mode) row by row. Exit code 0 only when all compared games are identical.
"""
import argparse
import gzip
import json
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
SKIP = {"arm", "trace_sha", "replay_sha"}


def load_trace(path):
    if not path.exists():
        return None
    with gzip.open(path, "rt") as f:
        return json.load(f)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("split")
    ap.add_argument("tag")
    ap.add_argument("ref_tag")
    ap.add_argument("--count", type=int, default=None)
    a = ap.parse_args()
    mine, ref = HERE / "runs" / a.split / a.tag, HERE / "runs" / a.split / a.ref_tag
    indices = sorted(int(p.name) for p in mine.glob("[0-9][0-9][0-9][0-9]") if (p / "result.json").exists())
    if a.count is not None:
        indices = [i for i in indices if i < a.count]
    same_res = same_tr = steps = 0
    result_diffs, trace_diffs, missing_traces = [], [], []
    for i in indices:
        r = json.loads((mine / f"{i:04d}" / "result.json").read_text())
        b = json.loads((ref / f"{i:04d}" / "result.json").read_text())
        bad = [k for k in r if k not in SKIP and r[k] != b[k]]
        if bad:
            result_diffs.append((i, bad))
        else:
            same_res += 1
        t_mine, t_ref = load_trace(mine / f"{i:04d}" / "trace.json.gz"), load_trace(ref / f"{i:04d}" / "trace.json.gz")
        if t_mine is None or t_ref is None:
            missing_traces.append(i)
            continue
        if t_mine == t_ref:
            same_tr += 1
            steps += len(t_mine)
        else:
            first = next((k for k, (x, y) in enumerate(zip(t_mine, t_ref)) if x != y), min(len(t_mine), len(t_ref)))
            trace_diffs.append((i, first, len(t_mine), len(t_ref)))
    print(f"== zero-diff {a.split}: {a.tag} vs {a.ref_tag}")
    print(f"games compared: {len(indices)} | result records identical (all fields except {sorted(SKIP)}): {same_res}/{len(indices)}")
    print(f"step traces identical (step, unit states, actions, mode): {same_tr}/{len(indices) - len(missing_traces)} compared, "
          f"{steps} steps total | traces missing on one side: {len(missing_traces)}")
    for i, bad in result_diffs[:10]:
        print(f"  result diff idx={i}: {bad}")
    for i, first, n1, n2 in trace_diffs[:10]:
        print(f"  trace diff idx={i}: first differing row {first} (rows {n1} vs {n2})")
    ok = not result_diffs and not trace_diffs and same_res == len(indices) and not missing_traces
    print("verdict:", "IDENTICAL" if ok else "DIFFERENT")
    sys.exit(0 if ok else 1)


if __name__ == "__main__":
    main()
