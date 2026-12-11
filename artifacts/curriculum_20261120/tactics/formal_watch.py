"""Inspect the first bound bait window in both formal replays, as player 2 only."""
from concurrent.futures import ProcessPoolExecutor,wait,FIRST_COMPLETED
import atexit
import gzip
import json
import os
from pathlib import Path
import sys
import time
from formal_panel_bait import HERE,ROOT,BASE,ARM,N,SPLIT
from replay_exchange import archive,observe
from run_games import read,write,sha

CTRL=None
PROC=None
OUT=HERE/'offline'


def startup():
    global CTRL, PROC
    observe.flags.FLAGS(['offline']) if not observe.flags.FLAGS.is_parsed() else None
    os.environ['SC2PATH']=str(ROOT/'StarCraftII')
    for attempt in range(6):
        try:
            PROC=observe.run_configs.get(version='4.10.0').start(want_rgb=False)
            CTRL=PROC.__enter__()
            atexit.register(PROC.close)
            return
        except Exception as err:
            if attempt==5 or not any(x in str(err).lower() for x in ('connect','port','socket')):raise
            time.sleep(.4*(attempt+1))


def watch(p,r,rows,left,right):
    ep=r['episode']
    frames=[dict(enemy_targets=[],confirmed=[]) for _ in rows]
    CTRL.start_replay(observe.sc.RequestStartReplay(replay_data=p.read_bytes(),map_data=observe.MAP.read_bytes(),
        observed_player_id=2,disable_fog=True,options=observe.sc.InterfaceOptions(raw=True)))
    first=2+8*left
    last=min(r['archive']['game_loops'],2+8*min(right+1,len(rows)-1))
    CTRL.step(first)
    ally_map={};enemy_map={}
    prev={}
    for loop in range(first,last+1):
        observation=CTRL.observe().observation
        assert observation.game_loop==loop
        units=[u for u in observation.raw_data.units if u.unit_type in observe.KINDS]
        friends={u.tag:u for u in units if u.owner==1};enemies={u.tag:u for u in units if u.owner==2}
        orders={e:observe.order_target(u,friends) for e,u in enemies.items()}
        j=(loop-2)//8
        if (loop-2)%8==0 and j<len(rows):
            observe.align(list(friends.values()),rows[j]['allies'],ally_map)
            observe.align(list(enemies.values()),rows[j]['visible_enemies'],enemy_map)
            frames[j]['enemy_targets']=[(e,t) for e,t in orders.items() if t]
        if loop>first:
            start=(loop-3)//8
            for e,u in enemies.items():
                if e in prev:
                    cd,t=prev[e]
                    if t and t==orders[e] and u.weapon_cooldown>max(0,cd-1)+.25:
                        frames[start]['confirmed'].append((loop,e,t))
        prev={e:(u.weapon_cooldown,orders[e]) for e,u in enemies.items()}
        if loop<last:CTRL.step(1)
    rev={v:k for k,v in {**ally_map,**enemy_map}.items()}
    alias=lambda tag:rev.get(tag,'unobserved_'+str(tag))
    for f in frames:
        f['enemy_targets']=[[alias(e),alias(t)] for e,t in f['enemy_targets']]
        f['confirmed']=[[loop,alias(e),alias(t)] for loop,e,t in f['confirmed']]
    return dict(replay_sha256=ep['replay_sha256'],frames=frames,observed_start=left+1,observed_through=(last-2)//8+1,
                sampling='Player 2, real SC2 loopback; the legal role-binding window only. Fields outside observed indices are empty; no triggered events or queries outside this window.')


def store(arm,seed,value):
    d=OUT/arm/'games';d.mkdir(parents=True,exist_ok=True)
    p=d/f'{seed}.json.gz'
    data=gzip.compress(json.dumps(value,separators=(',',':')).encode(),mtime=0)
    temp=d/f'.{seed}.{os.getpid()}.partial'
    temp.write_bytes(data)
    os.replace(temp,p)


def one(i):
    source=HERE/'offline_receipts'/f'{i:03d}.json'
    if source.is_file():return
    p,r,rows=archive(HERE,SPLIT,i,ARM);ep=r['episode'];seed=ep['sc2_seed']
    pulls=[j for j,row in enumerate(rows) if row['tactic']['phase']=='pull']
    if not pulls:
        # An explicit no-binding receipt prevents nontrigger episodes from dropping from the denominator.
        data=dict(frames=[],replay_sha256=ep['replay_sha256'],no_pull=True)
        store(ARM,seed,data)
        write(source,dict(seed=seed,pull=False,candidate=ep['replay_sha256']))
        return
    begin=pulls[0]
    last_phase=max(j for j,row in enumerate(rows) if row['tactic']['phase'] in ('pull','handoff'))
    end=max(last_phase+3,begin+8)
    old_path,old_res,old_rows=archive(HERE,SPLIT,i,BASE)
    assert rows[begin]['before']==old_rows[begin]['before']
    store(ARM,seed,watch(p,r,rows,begin,end))
    store(BASE,seed,watch(old_path,old_res,old_rows,begin,min(len(old_rows)-1,end)))
    write(source,dict(seed=seed,pull=True,begin=begin+1,end=end+1,candidate=ep['replay_sha256'],baseline=old_res['episode']['replay_sha256']))


if __name__=='__main__':
    w=int(sys.argv[1]);todo={i for i in range(1,N+1) if not (HERE/'offline_receipts'/f'{i:03d}.json').is_file()}
    with ProcessPoolExecutor(max_workers=w,initializer=startup) as pool:
        running=set();done=0
        while todo or running:
            ready=[i for i in sorted(todo) if (HERE/'games'/SPLIT/ARM/f'{i:03d}'/'completion.json').is_file()]
            for i in ready[:max(0,2*w-len(running))]:
                running.add(pool.submit(one,i));todo.remove(i)
            if running:
                finished,running=wait(running,timeout=4,return_when=FIRST_COMPLETED)
                for f in finished:
                    f.result();done+=1
                    if done%50==0:print(done,'verified',flush=True)
            else:time.sleep(3)
