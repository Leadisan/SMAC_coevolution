"""Count opponent weapon discharges offline from native player-2 replay observations."""
from concurrent.futures import ProcessPoolExecutor
import json
import os
import sys
from pathlib import Path
from absl import flags
from pysc2 import run_configs
from s2clientprotocol import sc2api_pb2 as sc
from run_solo import HERE,ROOT,read,write,sha

MAP = ROOT/'smacv2/smacv2/env/starcraft2/maps/SMAC_Maps/32x32_flat.SC2Map'
KINDS={4,73,74}


def watch(ctrl,p):
    episode=read(p)
    replay=p.with_name('episode.SC2Replay')
    assert sha(replay)==episode['replay']
    ctrl.start_replay(sc.RequestStartReplay(replay_data=replay.read_bytes(),map_data=MAP.read_bytes(),
         observed_player_id=2,disable_fog=True,options=sc.InterfaceOptions(raw=True)))
    first=2+8*(episode['start']-1)
    last=2+8*episode['steps']
    ctrl.step(first)
    prior={}
    shots={r['t']:0 for r in episode['windows']}
    for loop in range(first,last+1):
        obs=ctrl.observe().observation
        assert obs.game_loop==loop
        units=[u for u in obs.raw_data.units if u.unit_type in KINDS]
        allies=[u for u in units if u.owner==1];foes=[u for u in units if u.owner==2]
        current={u.tag:u.weapon_cooldown for u in foes}
        if loop>first:
            step=1+(loop-1-2)//8
            shots[step]+=sum(cd>max(0,prior[tag]-1)+.25 for tag,cd in current.items() if tag in prior)
        if loop<last and (loop-first)%8==0:
            row=episode['windows'][(loop-first)//8]
            assert [len(allies),len(foes)]==row['actual_living'],(episode['seed'],loop)
        prior=current
        if loop<last:ctrl.step(1)
    write(p.with_name('enemy_fire.json'),dict(seed=episode['seed'],replay=episode['replay'],
          start=episode['start'],shots=list(shots.values()),source='offline native SC2 observer player 2, one loop; own policy never receives these observations.'))


def work(batch):
    if not batch:return
    if not flags.FLAGS.is_parsed():flags.FLAGS(['enemy_observe'])
    os.environ['SC2PATH']=str(ROOT/'StarCraftII')
    conf=run_configs.get(version='4.10.0')
    with conf.start(want_rgb=False) as ctrl:
        for p in batch: watch(ctrl,p)
    return len(batch)


def equivalent(ref, candidate):
    assert ref['initial']==candidate['initial'] and ref['prefix']==candidate['prefix']
    assert ref['steps']==candidate['steps'] and ref['outcome']==candidate['outcome']
    keys=('t','hp0','hp1','actual_living','orders')
    assert [[r[k] for k in keys] for r in ref['windows']]==[[r[k] for k in keys] for r in candidate['windows']]


def verified_shots(game):
    if not game['windows']:return []
    folder=HERE/'games'/game['stage']/f"{game['index']:03}"/game['mode']
    if (folder/'enemy_fire.json').is_file() or game['mode']=='baseline' or game['changed']:
        obs=read(folder/'enemy_fire.json')
        assert obs['replay']==game['replay']
    else:
        base=read(folder.parent/'baseline/result.json')
        equivalent(base,game)
        obs=read(folder.parent/'baseline/enemy_fire.json')
        assert obs['replay']==base['replay']
    assert len(obs['shots'])==len(game['windows'])
    return obs['shots']


if __name__=='__main__':
    n=int(sys.argv[2]);stage=sys.argv[1]
    todo=[]
    for p in sorted((HERE/'games'/stage).glob('*/*/result.json')):
        j=read(p)
        if j['windows'] and (stage=='drill' or j['mode']=='baseline' or j['changed']) and not p.with_name('enemy_fire.json').is_file():todo.append(p)
    with ProcessPoolExecutor(max_workers=n) as pool:
        print(stage,list(pool.map(work,[todo[i::n] for i in range(n)])),flush=True)
