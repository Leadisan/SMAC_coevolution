"""Compare matched front-line rescue opportunities under the original and gated rescue."""
import gzip
import json
from collections import Counter
from pathlib import Path
from statistics import mean


HERE = Path(__file__).resolve().parent
STUDY = HERE.parent


def trace(root, split, arm, index):
    scene = root / "games" / split / arm / f"{index:03d}"
    receipt = json.loads((scene / "completion.json").read_text())
    with gzip.open(scene / str(receipt["attempt"]) / "trace.jsonl.gz", "rt") as file:
        return [json.loads(line) for line in file]


def measure():
    rows = []
    for scene in json.loads((HERE / "front_guard_dev_triggers.json").read_text())["rows"]:
        if not scene["triggers"] or scene["triggers"][0]["event"] != "rejoin_support":
            continue
        event = scene["triggers"][0]
        owner, step = event["owner"], event["step"]
        group, index = scene["split"], scene["scene"]
        original = trace(STUDY / "eval", group, "front_guard", index)
        gated = trace(STUDY / "followup", group, "urgent_guard", index)
        for old, new in zip(original[:step], gated[:step], strict=True):
            assert old["before"] == new["before"] and old["masks"] == new["masks"]
            if old["step"] < step:
                assert old["actions"] == new["actions"]
        active = gated[step-1]["tactic"].get("event") == "rejoin_support"
        assert active == (original[step-1]["actions"] == gated[step-1]["actions"])
        hp = []
        for path in [original, gated]:
            if len(path) < step + 4:
                hp.append(None)
            else:
                unit = path[step+3]["allies"].get(owner)
                hp.append(sum(unit[2:4]) if unit else 0)
        rows.append(dict(seed=scene["seed"], step=step, actor=owner, gate="allow" if active else "defer",
                         old_hp4=hp[0], new_hp4=hp[1],
                         difference=hp[1]-hp[0] if None not in hp else None))
    diffs = [r["difference"] for r in rows if r["difference"] is not None]
    result = dict(development="D1+D2", paired_opportunities=len(rows), complete_horizon=len(diffs),
                  gate_counts=dict(Counter(r["gate"] for r in rows)),
                  mean_hp_difference=mean(diffs) if diffs else None, rows=rows)
    (HERE / "urgent_local.json").write_text(json.dumps(result, indent=2) + "\n")


if __name__ == "__main__":
    measure()
