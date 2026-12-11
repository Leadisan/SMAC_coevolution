"""Verify matched native outcomes and measure the two independent interventions."""
from collections import Counter
import gzip
import hashlib
import json
from pathlib import Path

HERE = Path(__file__).resolve().parent
ARTIFACTS = HERE.parent
PRIOR = ARTIFACTS / "cycle_20261122"
RACES = ("protoss", "terran", "zerg")
ALL_PHASES = ("baseline", "new_skill", "existing_tree", "combined")


def read(path):
    return json.loads(path.read_bytes())


def write(path, obj):
    path.write_text(json.dumps(obj, ensure_ascii=False, indent=2) + "\n")


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def manifests(race):
    if race == "protoss":
        current = list((HERE/race/"manifests").glob("*.json"))
        history = [f for base in (PRIOR, ARTIFACTS/"races_20261121")
                   for f in (base/race/"manifests").glob("*.json")]
        held = ["A", "B", "C"]
    elif race == "terran":
        current = list((HERE/race/"panels").glob("*.json"))
        history = [f for base in (PRIOR, ARTIFACTS/"races_20261121")
                   for f in (base/race/"panels").glob("*.json")]
        held = ["Test1", "Test2", "Test3"]
    else:
        current = [HERE/race/"develop.json", HERE/race/"test.json"]
        history = [f for folder in (PRIOR/race, PRIOR/"swarm", ARTIFACTS/"races_20261121"/race)
                   for f in folder.glob("*.json") if f.stat().st_size < 8_000_000]
        held = ["test"]
    return [p for p in current if p.stem in held], [p for p in current if p.stem not in held] + history


def episode_layout(ep):
    config = ep["episode_config"]
    teams = config["team_gen"]
    return json.dumps([teams["ally_team"], teams["enemy_team"],
                       config["ally_start_positions"]["item"],
                       config["enemy_start_positions"]["item"]], separators=(",", ":"), sort_keys=True)


def partitions():
    report = {}
    for race in RACES:
        held, rest = manifests(race)
        records = [ep for p in held for ep in read(p)["episodes"]]
        old_seeds, old_layouts, sources = set(), set(), []
        for p in rest:
            blob = read(p)
            if not isinstance(blob, dict) or "env_args" not in blob:
                continue
            eps = blob.get("episodes")
            if not eps or not isinstance(eps[0], dict) or "episode_config" not in eps[0]:
                continue
            sources.append(str(p.relative_to(ARTIFACTS)))
            for ep in eps:
                old_seeds.add(ep["sc2_seed"])
                old_layouts.add(episode_layout(ep))
        seeds = {ep["sc2_seed"] for ep in records}
        layouts = {episode_layout(ep) for ep in records}
        expected = expected_seeds(race)
        assert len(records) == len(layouts) == len(seeds) == len(expected) and seeds == expected
        assert not (seeds & old_seeds or layouts & old_layouts), race
        report[race] = dict(current=len(seeds), previous_distinct_seeds=len(old_seeds),
                            previous_distinct_layouts=len(old_layouts), shared_seeds=0,
                            shared_layouts=0, checked_manifests=sources)
    return report


def expected_seeds(race):
    protocol = read(HERE/"protocol.json")
    return {s + k for s in protocol["races"][race]["opening_blocks"]
            for k in range(protocol["independent_per_block"])}


def verify_result(folder, row):
    path = (folder/row["result_path"]).resolve()
    assert path.is_relative_to(folder) and path.is_file(), path
    record = read(path)
    ep = record.get("episode", record)
    seed = ep.get("sc2_seed", ep.get("seed"))
    initial = ep.get("initial_state_sha256", ep.get("initial"))
    scenario = ep.get("scenario_sha256", ep.get("scenario"))
    assert row["outcome"] in ("win", "loss", "draw")
    assert [seed, initial, scenario, ep["outcome"], record["arm"]] == [
        row[k] for k in ("seed", "initial", "scenario", "outcome", "arm")], path
    assert ep.get("complete", True) and ep.get("balance_audit", {}).get("passed", True)
    assert not record.get("errors", 0), path
    replay_hash = ep.get("replay_sha256") or record.get("replay_sha") or record["replay"]
    assert sha(path.parent/"episode.SC2Replay") == replay_hash
    trace_path, = path.parent.glob("*.gz")
    assert sha(trace_path) == (record.get("trace_sha") or record["trace"])
    with gzip.open(trace_path, "rt") as file:
        if trace_path.name.endswith("jsonl.gz"):
            frames = [json.loads(s) for s in file]
        else:
            frames = json.load(file)
    assert len(frames) == ep["steps"] and frames
    return frames


def observation_actions(frame):
    if isinstance(frame, dict):
        visible = frame.get("visible_enemies", frame.get("enemies"))
        return (frame["allies"], visible, frame.get("masks")), frame["actions"]
    return (frame[1], frame[2], None), frame[3]


def first_difference(old_frames, new_frames):
    for beat, (x, y) in enumerate(zip(old_frames, new_frames)):
        obs, old = observation_actions(x)
        other, new = observation_actions(y)
        if obs != other:
            return dict(kind="state_before_action", decision=beat+1)
        if old != new:
            actors = [f"u{i}" for i, (a, b) in enumerate(zip(old,new)) if a!=b]
            return dict(kind="action", decision=beat+1, actors=actors, old=old, new=new)
    return dict(kind="same" if len(old_frames)==len(new_frames) else "length")


def verify_race(race, arm_map):
    folder = HERE/race
    packed = read(folder/"native_rows.json")
    keys = set(arm_map)
    assert set(ALL_PHASES[:3]) <= keys <= set(ALL_PHASES) and len(set(arm_map.values()))==len(keys)
    matrix = {p:{} for p in arm_map}
    phases = {arm: phase for phase, arm in arm_map.items()}
    episodes = {ep["sc2_seed"]:ep["sha256"] for f in manifests(race)[0] for ep in read(f)["episodes"]}
    for row in packed:
        phase = phases[row["arm"]]
        seed = row["seed"]
        assert seed not in matrix[phase] and episodes[seed]==row["scenario"]
        frames = verify_result(folder, row)
        matrix[phase][seed] = (row, frames)
    seeds = sorted(expected_seeds(race))
    assert all(set(rows)==set(seeds) for rows in matrix.values())
    for seed in seeds:
        assert len({(r[seed][0]["scenario"], r[seed][0]["initial"]) for r in matrix.values()}) == 1
    base = matrix["baseline"]
    groups = read(HERE/"protocol.json")["races"][race]["opening_blocks"]
    summary = {"completed_openings":len(seeds), "verified_native_games":len(packed), "arms":{}}
    examples = {}
    for phase, rows in matrix.items():
        outcomes = Counter(rows[s][0]["outcome"] for s in seeds)
        wins = lambda m,s: int(m[s][0]["outcome"] == "win")
        gain = [s for s in seeds if wins(rows,s)>wins(base,s)]
        lost = [s for s in seeds if wins(rows,s)<wins(base,s)]
        diffs = {s:first_difference(base[s][1], rows[s][1]) for s in seeds}
        kinds = Counter(d["kind"] for d in diffs.values())
        for s,d in diffs.items():
            if d["kind"]=="same":
                assert base[s][0]["outcome"]==rows[s][0]["outcome"], (race,s,phase)
        examples[phase] = diffs
        summary["arms"][phase] = dict(name=arm_map[phase], wins=outcomes["win"], draws=outcomes["draw"],
            losses=outcomes["loss"], wins_by_block=[sum(wins(rows,s) for s in seeds if 0<=s-g<1000) for g in groups],
            rescued=gain, lost=lost, changed_action_games=kinds["action"], same=kinds["same"],
            mismatched_prefix=kinds["state_before_action"]+kinds["length"])
    if "combined" in matrix:
        interactions = [wins(matrix["combined"],s)-wins(matrix["new_skill"],s)
                        -wins(matrix["existing_tree"],s)+wins(base,s) for s in seeds]
        summary["interaction_net_wins"] = sum(interactions)
        summary["interaction_by_opening"] = dict(Counter(interactions))
    write(folder/"first_divergences.json",examples)
    return summary


if __name__ == "__main__":
    import sys
    if sys.argv[1:] == ["partitions"]:
        data = partitions()
        write(HERE/"partitions.json", data)
        print({r:(v["current"],v["previous_distinct_seeds"]) for r,v in data.items()})
    else:
        mappings = read(HERE/"arm_map.json")
        summary = {r:verify_race(r,mappings[r]) for r in RACES}
        write(HERE/"native_audit.json",summary)
        print(json.dumps(summary, ensure_ascii=False))
