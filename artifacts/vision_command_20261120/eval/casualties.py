"""Compare permanent unit losses following the first divergent team command."""
from collections import Counter
from math import ceil
from pathlib import Path
import sys

import mpyq
from s2protocol import versions
from experiment import BASE, HERE, SIZES, home, read, sha, write


DECODER = versions.build(75689)
TYPES = {"Zealot", "Stalker", "Colossus"}
SIDE = {1:"friendly", 2:"enemy"}


def deaths(split, arm, index):
    scene = home(split,arm,index)
    folder = scene/str(read(scene/"completion.json")["attempt"])
    archive = folder/"episode.SC2Replay"
    assert sha(archive) == read(folder/"result.json")["archive"]["replay_sha256"]
    replay = mpyq.MPQArchive(str(archive))
    units = {}
    events = []
    for row in DECODER.decode_replay_tracker_events(replay.read_file("replay.tracker.events")):
        event = row["_event"]
        tag = (row.get("m_unitTagIndex"),row.get("m_unitTagRecycle"))
        if event.endswith("UnitBornEvent"):
            name = row["m_unitTypeName"].decode()
            if name in TYPES:
                units[tag] = (SIDE[row["m_controlPlayerId"]],name)
        elif event.endswith("UnitDiedEvent") and tag in units:
            side,name = units[tag]
            loop = row["_gameloop"]
            events.append(dict(step=max(1,ceil((loop-2)/8)), loop=loop, side=side, type=name))
    assert Counter(value[0] for value in units.values()) == {"friendly":5,"enemy":5}
    return events


def study(arm, splits):
    totals = {key:Counter() for key in ("original","candidate")}
    cases = []
    for split in splits:
        assert split in ("D1","D2","R")
        folder = HERE/"reports"/arm
        paired = read(folder/f"{split}_pairs.json")
        assert len(paired) == SIZES[split]
        for record in paired:
            start = record["actual_first_divergence"]
            if start is None:
                continue
            case = {key:record[key] for key in ("split","scene","seed","baseline","candidate","actual_first_divergence")}
            for variant,label in ((BASE,"original"),(arm,"candidate")):
                pending = [ev for ev in deaths(split,variant,record["scene"]) if ev["step"] >= start]
                four = [ev for ev in pending if ev["step"] < start+4]
                for event in four:
                    totals[label][event["side"]] += 1
                first = {side:next((e for e in pending if e["side"]==side),None) for side in SIDE.values()}
                case[label+"_losses"] = dict(four_steps=four,next_by_side=first)
            cases.append(case)
    write(HERE/"reports"/arm/("casualties_"+"_".join(splits)+".json"),dict(
        metric="Permanent deaths from the SC2 tracker. Four decisions from the first command difference in each divergent pair, conditional on a recorded divergence.",
        split=splits, changed_games=len(cases), four_step_deaths=totals, cases=cases,
    ))
    print(arm,len(cases),{k:dict(v) for k,v in totals.items()})


if __name__ == "__main__":
    study(sys.argv[1],sys.argv[2:])
