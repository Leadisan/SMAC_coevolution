"""Offline raw replay playback as player 2. No controller/agent is instantiated."""
import argparse
from collections import Counter, defaultdict
from concurrent.futures import ProcessPoolExecutor
import gzip
from hashlib import sha256
import json
from math import hypot
import os
from pathlib import Path
import tempfile

from absl import flags
import mpyq
from pysc2 import run_configs
from s2clientprotocol import sc2api_pb2 as sc

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
EVAL = ROOT / 'artifacts/vision_advance_20261120/eval'
MAP = ROOT / 'smacv2/smacv2/env/starcraft2/maps/SMAC_Maps/32x32_flat.SC2Map'
KINDS = {4, 73, 74}
ATTACK = 23


def read(path):
    return json.loads(path.read_text())


def units_match(unit, archived):
    return (unit.unit_type == archived[0] and abs(unit.pos.x-archived[1][0]) <= .00051
            and abs(unit.pos.y-archived[1][1]) <= .00051
            and abs(unit.health-archived[2]) <= .0051 and abs(unit.shield-archived[3]) <= .0051)


def align(raw_units, archived, mapping):
    by_tag = {u.tag:u for u in raw_units}
    for key, value in archived.items():
        if key in mapping:
            assert units_match(by_tag[mapping[key]], value), (key, value, by_tag[mapping[key]])
        else:
            fits = [u.tag for u in raw_units if u.tag not in mapping.values() and units_match(u,value)]
            assert len(fits) == 1, (key, value, fits)
            mapping[key] = fits[0]


def order_target(unit, allies):
    if not unit.orders: return None
    order = unit.orders[0]
    return order.target_unit_tag if order.ability_id == ATTACK and order.target_unit_tag in allies else None


def nearest(enemy, allies):
    ds = {tag:hypot(a.pos.x-enemy.pos.x,a.pos.y-enemy.pos.y) for tag,a in allies.items()}
    minimum = min(ds.values(),default=0.)
    return {tag for tag,d in ds.items() if d <= minimum + .001}


def watch(ctrl, split, index):
    game = EVAL / 'games' / split / 'split_muster' / f'{index:03}'
    receipt = read(game/'completion.json'); attempt=game/str(receipt['attempt'])
    assert sha256((attempt/'result.json').read_bytes()).hexdigest() == receipt['sha']
    r=read(attempt/'result.json'); ep=r['episode']; seed=ep['sc2_seed']
    assert r['archive']['physical_map'] == str(MAP) and r['archive']['game_version']=='4.10.0.75689'
    replay=(attempt/'episode.SC2Replay').read_bytes(); assert sha256(replay).hexdigest()==ep['replay_sha256']
    tr=attempt/'trace.jsonl.gz';assert sha256(tr.read_bytes()).hexdigest()==r['trace_sha']; rows=[json.loads(b) for b in gzip.open(tr,'rt')]
    assert len(rows)==ep['steps'] and rows[-1]['done']
    ctrl.start_replay(sc.RequestStartReplay(replay_data=replay,map_data=MAP.read_bytes(),observed_player_id=2,disable_fog=True,options=sc.InterfaceOptions(raw=True)))
    ally_map,enemy_map={},{}; snapshots=[]; counters=Counter(); assigned_history={}; previous={}; first_attack={}; early_loss=None
    orders_nearest=Counter(); sampled_already=set(); examples={}; fired_set=set(); assigned_attacks=set(); confirmed=[]
    initial_tagsets=None; n_grid=0; previous_enemy={}; first_nonempty=None
    last_frame_loop=2+8*(len(rows)-1); final_loop=r['archive']['game_loops']
    def close_window():
        if not snapshots:return
        snap=snapshots[-1]; snap['fired']=sorted(fired_set);snap['assigned_fire']=[list(x) for x in sorted(assigned_attacks)];snap['confirmed']=confirmed[:]
        fired_set.clear();assigned_attacks.clear();confirmed.clear()
    ctrl.step(2)
    for expected in range(2,final_loop+1):
        observation=ctrl.observe();loop=observation.observation.game_loop
        assert loop==expected,(seed,loop,expected)
        all_u=[u for u in observation.observation.raw_data.units if u.unit_type in KINDS]
        allies={u.tag:u for u in all_u if u.owner==1}; enemies={u.tag:u for u in all_u if u.owner==2}; foe_orders={tag:order_target(e,allies) for tag,e in enemies.items()}
        if initial_tagsets is None:
            assert len(allies)==len(enemies)==5;initial_tagsets=(set(allies),set(enemies))
        if early_loss is None and (len(allies)<5 or len(enemies)<5):
            early_loss={'loop':loop,'allied_loss':sorted(initial_tagsets[0]-set(allies)),'enemy_loss':sorted(initial_tagsets[1]-set(enemies))}
        for tag, enemy in enemies.items():
            target=foe_orders[tag];near=nearest(enemy,allies)
            if target:
                if not first_nonempty: first_nonempty=loop
                if tag not in first_attack:
                    first_attack[tag]={'loop':loop,'target':target,'nearest':target in near}
                orders_nearest['targeted_enemy_loops']+=1
                orders_nearest['target_is_current_nearest']+=int(target in near)
                old=assigned_history.get(tag)
                if old==target and target not in near:
                    orders_nearest['persistent_target_currently_farther']+=1
                    if 'persist_farther' not in examples: examples['persist_farther']=dict(loop=loop,enemy=tag,target=target,near=sorted(near))
                assigned_history[tag]=target
            else:assigned_history.pop(tag,None)
            if tag in previous:
                prev_target,cd=previous[tag]
                if enemy.weapon_cooldown>max(0.,cd-1)+.25:
                    fired_set.add(tag)
                    if prev_target and prev_target==target:
                        assigned_attacks.add((tag,target)); confirmed.append([loop,tag,target])
            previous[tag]=(target,enemy.weapon_cooldown)
        grid=(loop-2)%8==0 and loop<=last_frame_loop
        if grid:
            close_window();idx=(loop-2)//8; row=rows[idx]
            assert len(allies)==len(row['allies']), (seed,loop,'alive mismatch')
            align(list(allies.values()),row['allies'],ally_map);align(list(enemies.values()),row['visible_enemies'],enemy_map)
            snapshots.append({'step':idx+1,'loop':loop,'alive':[len(allies),len(enemies)],
                              'enemy_targets':[[e,t] for e,t in sorted(foe_orders.items()) if t],
                              'allied_effective_hp':{k:round(allies[v].health+allies[v].shield,3) for k,v in ally_map.items() if v in allies}})
            n_grid+=1
        if loop<final_loop:ctrl.step(1)
    close_window();assert n_grid==len(rows) and len(ally_map)==5 and len(first_attack)<=5
    # Map enemy tags missing from all public sightings to an explicit offline-only identifier.
    reverse={v:k for k,v in {**ally_map,**enemy_map}.items()}; reverse.update((tag,'unseen_'+str(tag)) for tag in initial_tagsets[1]-set(enemy_map.values()))
    tag=lambda t:reverse[t]
    for snap in snapshots:
        for col in ('enemy_targets','assigned_fire'):
            snap[col]=[[tag(e),tag(t)] for e,t in snap[col]]
        snap['fired']=[tag(e) for e in snap['fired']];snap['confirmed']=[[l,tag(e),tag(t)] for l,e,t in snap['confirmed']]
    if early_loss:
        for key in ('allied_loss','enemy_loss'):early_loss[key]=[tag(t) for t in early_loss[key]]
    ex=examples.get('persist_farther');
    if ex: ex.update(enemy=tag(ex['enemy']),target=tag(ex['target']),near=[tag(t) for t in ex['near']])
    result=dict(split=split,index=index,seed=seed,outcome=ep['outcome'],replay_sha256=ep['replay_sha256'],trace_sha256=r['trace_sha'],first_loss=early_loss,first_orders={tag(e):dict(loop=v['loop'],nearest=v['nearest'],target=tag(v['target'])) for e,v in first_attack.items()},order_stats=orders_nearest,examples=examples,frames=snapshots)
    target=HERE/'games'/f'{seed}.json.gz';target.parent.mkdir(parents=True,exist_ok=True)
    with tempfile.NamedTemporaryFile(dir=target.parent,delete=False) as tmp:
        tmp.write(gzip.compress(json.dumps(result,separators=(',',':')).encode(),mtime=0)); tmpname=tmp.name
    os.replace(tmpname,target)
    return seed


def run_batch(scenes):
    flags.FLAGS(['observe']) if not flags.FLAGS.is_parsed() else None
    os.environ['SC2PATH']=str(ROOT/'StarCraftII'); config=run_configs.get(version='4.10.0'); count=0
    with config.start(want_rgb=False) as ctrl:
        for split,index in scenes:
            watch(ctrl,split,index);count+=1
    return count


if __name__=='__main__':
    cli=argparse.ArgumentParser();cli.add_argument('--workers',type=int,default=12);cli.add_argument('--sample',action='store_true');args=cli.parse_args()
    scenes=[('D1',3),('D1',4)] if args.sample else [(s,i) for s,n in [('D1',64),('D2',64),('R',128)] for i in range(1,n+1)]
    scenes=[(s,i) for s,i in scenes if not (HERE/'games'/f'{dict(D1=120100000,D2=120200000,R=120300000)[s]+i-1}.json.gz').is_file()]
    chunks=[scenes[j::args.workers] for j in range(min(args.workers,len(scenes)))];
    with ProcessPoolExecutor(max_workers=args.workers) as ex:print('completed',list(ex.map(run_batch,chunks)),flush=True)
