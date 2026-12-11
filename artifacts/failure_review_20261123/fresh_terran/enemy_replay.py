"""Read actual enemy target orders from native replays with the opposing player's observer."""
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
import gzip
import json
import math
import os
import sys
import time

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
os.environ["SC2PATH"] = str(ROOT / "StarCraftII")
os.environ["TMPDIR"] = str(HERE / "tmp")
from absl import flags
from pysc2 import run_configs
from s2clientprotocol import sc2api_pb2 as sc


def record(ctrl, folder, mapdata):
    def read(filename):
        with gzip.open(folder / filename, "rt") as f:
            return json.load(f)
    truth = read("observed_after.json.gz")
    trace = read("trace.json.gz")
    ctrl.start_replay(sc.RequestStartReplay(replay_data=(folder/"episode.SC2Replay").read_bytes(),
        map_data=mapdata, observed_player_id=2, disable_fog=True,
        options=sc.InterfaceOptions(raw=True, score=False)))
    ctrl.step(2)
    by_tag = {}
    cooldown = {}
    frames = []
    for idx, decision in enumerate(trace):
        obs = ctrl.observe().observation
        assert obs.game_loop == truth[idx][0] and decision["step"] == idx + 1
        units = [u for u in obs.raw_data.units if u.owner in (1,2) and u.unit_type in (48,51,54)]
        if idx == 0:
            for unit in units:
                candidates = [k for k,(typ,hp,x,y) in truth[0][unit.owner].items()
                              if typ == unit.unit_type and math.hypot(x-unit.pos.x,y-unit.pos.y)<.003]
                assert len(candidates)==1
                by_tag[unit.tag] = ("u" if unit.owner==1 else "e")+candidates[0]
            assert len(by_tag)==len(set(by_tag.values()))==10
        targets = {}
        fired = []
        for unit in units:
            if unit.owner != 2 or unit.unit_type==54:
                continue
            name = by_tag[unit.tag]
            if name in cooldown and unit.weapon_cooldown>max(0,cooldown[name]-8)+.4:
                fired.append(name)
            cooldown[name]=unit.weapon_cooldown
            if unit.orders and unit.orders[0].ability_id in (23,3674):
                target=by_tag.get(unit.orders[0].target_unit_tag)
                if target and target.startswith("u"):
                    targets[name]=target
        frames.append(dict(step=idx+1,targets=targets,fired_since_previous_frame=fired))
        if idx+1<len(trace):
            ctrl.step(8)
    tmp = folder/"enemy_orders.tmp.gz"
    with gzip.open(tmp,"wt") as f:
        json.dump(frames,f,separators=(",",":"))
    tmp.replace(folder/"enemy_orders.json.gz")


def batch(tasks):
    if not flags.FLAGS.is_parsed():
        flags.FLAGS(["replay"])
    mapdata=(ROOT/"smacv2/smacv2/env/starcraft2/maps/SMAC_Maps/32x32_flat.SC2Map").read_bytes()
    with run_configs.get(version="4.10.0").start(want_rgb=False) as ctrl:
        for folder in tasks:
            for _ in range(300):
                if (folder/"observed_after.json.gz").exists():
                    break
                time.sleep(2)
            record(ctrl,folder,mapdata)
    return len(tasks)


if __name__=="__main__":
    tasks=[HERE/"games"/s/"join_line"/f"{i:03}" for i in range(1,201) for s in ("S1","S2","S3")]
    tasks=[d for d in tasks if not (d/"enemy_orders.json.gz").exists()]
    if len(sys.argv)>1:
        tasks=tasks[:int(sys.argv[1])]
    with ProcessPoolExecutor(6) as pool:
        print("audited",sum(pool.map(batch,[tasks[i:i+10] for i in range(0,len(tasks),10)])))
