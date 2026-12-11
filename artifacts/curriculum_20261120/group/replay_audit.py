"""Game-loop raw streams for both players; audit only, never used by deployable skills."""
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
import os
import sys
from absl import flags
from pysc2 import run_configs
from s2clientprotocol import sc2api_pb2 as sc
from native_groups import HERE,ROOT,read,write,sha

MAP=ROOT/'smacv2/smacv2/env/starcraft2/maps/SMAC_Maps/32x32_flat.SC2Map'
def active_order(u):
    if u.orders and u.orders[0].ability_id==23:
        return u.orders[0].target_unit_tag or None
def watch(ctrl,p):
    dest=p.parent/'replay_metrics.json'
    if dest.exists():return
    r=read(p)
    if r['binding'] is None:return
    replay=HERE/r['replay']; assert sha(replay)==r['replay_sha']
    raw=replay.read_bytes(); b=r['binding']
    mapping={}
    for s, letter in zip(r['measure'][0],('u','e')):
        mapping.update({row[3]:letter+key for key,row in s.items()})
    start=2+(r['start']-1)*8; stop=min(2+r['steps']*8,start+40)
    end=min(2+r['steps']*8,start+88)
    out={}; phases=['window','followup']
    for player,letter in ((1,'u'),(2,'e')):
        ctrl.start_replay(sc.RequestStartReplay(replay_data=raw,map_data=MAP.read_bytes(),observed_player_id=player,disable_fog=True,options=sc.InterfaceOptions(raw=True)))
        ctrl.step(start);prev={}; temp={phase:{'shots':Counter(),'directed_shots':Counter(),'orders_target_loops':Counter(),
                                      'loss':Counter(),'gain':Counter(),'death_loops':{}} for phase in phases}
        for loop in range(start,end+1):
            ob=ctrl.observe().observation; assert ob.game_loop==loop
            units={mapping[u.tag]:u for u in ob.raw_data.units if u.owner==player and u.tag in mapping}
            if loop==start:
                for a,u in units.items():
                    old=r['measure'][0][player-1][a[1:]]
                    assert abs(u.health-old[0])<.01 and abs(u.shield-old[1])<.01
            else:
                bucket=temp['window' if loop<=stop else 'followup']
                for a,past in prev.items():
                    now=units.get(a)
                    priorhp=[past.health,past.shield]
                    hp=[now.health,now.shield] if now else [0,0]
                    bucket['loss'][a]+=sum(max(0,x-y) for x,y in zip(priorhp,hp))
                    bucket['gain'][a]+=sum(max(0,y-x) for x,y in zip(priorhp,hp))
                    if now is None:
                        bucket['death_loops'][a]=loop
                        continue
                    target=mapping.get(active_order(now)); pretarget=mapping.get(active_order(past))
                    if target:bucket['orders_target_loops'][a+'>'+target]+=1
                    if now.weapon_cooldown>max(0.,past.weapon_cooldown-1)+.25:
                        bucket['shots'][a]+=1
                        if target and target==pretarget:
                            bucket['directed_shots'][a+'>'+target]+=1
            prev=units
            if loop<end:ctrl.step(1)
        out[letter]=temp
    write(dest,{'replay_sha':r['replay_sha'],'start':start,'stop':stop,'end':end,'player_own_view':out})
def chunk(files):
    if not flags.FLAGS.is_parsed():flags.FLAGS(['group-audit'])
    conf=run_configs.get(version='4.10.0')
    with conf.start(want_rgb=False) as ctrl:
        for f in files:watch(ctrl,f)
def batch(phase,workers,sizes):
    files=[p for p in sorted((HERE/'games'/phase).glob('*/*/*/result.json')) if int(p.parents[2].name) in sizes and not (p.parent/'replay_metrics.json').exists() and read(p)['binding']]
    if not files:return
    groups=[files[i:i+12] for i in range(0,len(files),12)]
    with ProcessPoolExecutor(max_workers=workers) as pool:
        for _ in pool.map(chunk,groups):pass
    print('audited',len(files),flush=True)
if __name__=='__main__':
    batch(sys.argv[1],int(sys.argv[2]),set(map(int,sys.argv[3].split(','))) if len(sys.argv)>3 else {2,3,4,5})
