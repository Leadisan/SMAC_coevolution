"""Check replay contents against the actual map resolved by the SMAC registry."""
import argparse
import json
from pathlib import Path
from mpyq import MPQArchive
from s2protocol import versions

from run import ARMS, HERE, ROOT, read, sha, write
from smacv2.env.starcraft2.maps import smac_maps

MAPS = ROOT / "smacv2/smacv2/env/starcraft2/maps"
REGISTRY = MAPS / "smac_maps.py"
logical = "10gen_protoss"
physical = MAPS / "SMAC_Maps" / (smac_maps.map_param_registry[logical]["map_name"] + ".SC2Map")


def verify(split):
    code = versions.build(75689)
    checked = {}
    for arm in ARMS:
        directory = HERE / split / arm
        games = read(directory / "episodes.json")
        rows = []
        for game in games:
            replay = Path(game["replay"])
            archive = MPQArchive(str(replay))
            meta = json.loads(archive.read_file("replay.gamemetadata.json"))
            assert Path(meta["MapName"]).resolve() == physical
            assert meta["BaseBuild"] == "Base75689" and meta["GameVersion"] == "4.10.0.75689"
            header = versions.latest().decode_replay_header(archive.header["user_data_header"]["content"])
            assert header["m_version"]["m_baseBuild"] == 75689
            events = list(code.decode_replay_tracker_events(archive.read_file("replay.tracker.events")))
            assert events and archive.read_file("replay.game.events")
            last_loop = header["m_elapsedGameLoops"]
            assert last_loop == 2 + 8 * game["steps"], (arm, game["episode"], last_loop, game["steps"])
            rows.append({"episode": game["episode"], "sha256": sha(replay),
                         "tracker_events": len(events), "elapsed_sc2_loops": last_loop})
        checked[arm] = rows
    write(HERE / f"archive_audit_{split}.json", {
        "status": "complete", "map_registry_sha256_at_audit": sha(REGISTRY),
        "logical_distribution_map": logical, "physical_map_from_all_replays": str(physical),
        "physical_map_sha256_at_audit": sha(physical), "game_version": "4.10.0.75689",
        "original_hashed_map_file": str(MAPS / "SMAC_Maps" / (logical + ".SC2Map")),
        "map_identity_note": "The inherited runner lists a different, logical-name map file in its source hashes; each replay records the path of the physical flat map. Replay data has no physical map file content hash.",
        "by_arm": checked})


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("split", choices=("development", "fresh"))
    verify(parser.parse_args().split)
