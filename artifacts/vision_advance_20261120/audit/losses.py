"""Test the model's casualty prediction using permanent SC2 replay deaths."""
import json
from collections import Counter
from pathlib import Path
import sys


HERE = Path(__file__).resolve().parent
EVAL = HERE.parent / "eval"
sys.path.insert(0, str(HERE.parents[1] / "vision_command_20261120/eval"))
import casualties as tracker


def home(split, arm, scene):
    directory = HERE.parent / "follow" if arm == "follow_step" else EVAL
    return directory / "games" / split / arm / f"{scene:03}"


tracker.home = home


def summarize():
    totals = {}
    for split, size in (("D1",64), ("D2",64), ("R",128)):
        records = json.loads((EVAL / f"manifests/{split}.json").read_text())["episodes"]
        group = {}
        for arm in ("split_muster", "screen_refined", "advance", "follow_step"):
            counts = Counter()
            for index, scene in enumerate(records, 1):
                types = scene["episode_config"]["team_gen"]["ally_team"]
                counts["own_zealots_spawned"] += types.count("zealot")
                for death in tracker.deaths(split, arm, index):
                    counts[death["side"]] += 1
                    if death["side"] == "friendly" and death["type"] == "Zealot":
                        counts["own_zealots_lost"] += 1
            group[arm] = counts
        assert len(records) == size
        totals[split] = group
    (HERE / "losses.json").write_text(json.dumps(totals, indent=2)+"\n")
    print(totals["R"])


if __name__ == "__main__":
    summarize()
