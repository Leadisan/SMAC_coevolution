"""Post-game referee labels for visible opponents in training games only."""
from pathlib import Path
from concurrent.futures import ProcessPoolExecutor
import gzip,hashlib,json,math,os,sys
from absl import flags
from pysc2 import run_configs
from s2clientprotocol import sc2api_pb2 as sc
HERE=Path(__file__).resolve().parent;H=HERE.parent;ROOT=H.parents[1]
sys.path.insert(0,str(ROOT/'artifacts/opponent_skill_audit_20261120/opponent'))
from observe import align,KINDS,MAP
def read(p):return json.loads(p.read_text())
def inputs():
    old=read(H/'experience/all_openings.json')
    tasks=[ROOT/v['path'] for v in sorted(old,key=lambda x:x['seed']) if v['role']=='development']
    fresh=[]
    for st in ['train1','train2','train3','trainextra1','trainextra2','trainextra3']:
        for m in sorted((H/'trials/games'/st/'giant_cover_switch').glob('*/complete.json')):
            fresh.append(m.parent/str(read(m)['attempt'])/'result.json')
    # One development opening per seed. Deterministic selection independent of terminal labels.
    unique={read(p)['episode']['sc2_seed']:p for p in tasks+fresh}
    return [p for s,p in sorted(unique.items(),key=lambda item:hashlib.sha256(str(item[0]).encode()).hexdigest())][:216]
def label(ctrl,p):
    result=read(p);ep=result['episode'];replay=p.with_name('episode.SC2Replay').read_bytes()
    assert hashlib.sha256(replay).hexdigest()==ep['replay_sha256']
    with gzip.open(p.with_name('trace.jsonl.gz'),'rt') as fd:rows=list(map(json.loads,fd))
    ctrl.start_replay(sc.RequestStartReplay(replay_data=replay,map_data=MAP.read_bytes(),observed_player_id=2,disable_fog=True,options=sc.InterfaceOptions(raw=True)))
    ally_map={};enemy_map={};labels=[];ctrl.step(2)
    for j,f in enumerate(rows):
        obs=ctrl.observe().observation;assert obs.game_loop==2+8*j
        units=[u for u in obs.raw_data.units if u.unit_type in KINDS]
        ours=[u for u in units if u.owner==1];foes=[u for u in units if u.owner==2]
        align(ours,f['allies'],ally_map);align(foes,f['visible_enemies'],enemy_map)
        reverse={tag:a for a,tag in ally_map.items()};bytag={u.tag:u for u in foes};frame={}
        for e in f['visible_enemies']:
            v=bytag[enemy_map[e]];order=v.orders[0] if v.orders else None
            t=reverse.get(order.target_unit_tag) if order and order.ability_id in (23,3674) else None
            frame[e]=[t,round(v.weapon_cooldown,3)]
        labels.append(frame)
        if j+1<len(rows):ctrl.step(8)
    out=dict(seed=ep['sc2_seed'],trace=str(p.with_name('trace.jsonl.gz').relative_to(ROOT)),sha=result['trace_sha'],labels=labels)
    dest=HERE/'labels'/f"{ep['sc2_seed']}.json.gz";tmp=dest.with_suffix('.tmp')
    tmp.write_bytes(gzip.compress(json.dumps(out,separators=(',',':')).encode(),mtime=0));tmp.replace(dest)
def batch(group):
    os.environ['SC2PATH']=str(ROOT/'StarCraftII')
    if not flags.FLAGS.is_parsed():flags.FLAGS(['offline-replay'])
    with run_configs.get(version='4.10.0').start(want_rgb=False) as ctrl:
        for p in group:label(ctrl,p)
def main():
    ps=inputs();(HERE/'training_sources.json').write_text(json.dumps([str(p.relative_to(ROOT)) for p in ps]))
    ps=[p for p in ps if not (HERE/'labels'/f"{read(p)['episode']['sc2_seed']}.json.gz").exists()]
    with ProcessPoolExecutor(4) as pool:list(pool.map(batch,[ps[i:i+12] for i in range(0,len(ps),12)]))
    print('sealed training replays',len(list((HERE/'labels').glob('*.json.gz'))))
if __name__=='__main__':main()
