"""Native Zerg development runs for the public-observation joint-option planner."""
import os
from pathlib import Path
import sys
from concurrent.futures import ProcessPoolExecutor
from contextlib import ExitStack
import fcntl
import time
HERE=Path(__file__).resolve().parent
ROOT=HERE.parents[2]; OLD=ROOT/'artifacts/races_20261121/zerg'
sys.path.insert(0,str(OLD))
import run as native
import policy
native.HERE=HERE
os.environ['TMPDIR']=str(HERE/'tmp')
original=policy.make_policy
def choose(name):
    if name.startswith('credit_'):
        from early_attribution import Controller
        return Controller(name)
    if name.startswith('chance_'):
        from risky_game import Controller
        return Controller(name)
    if name.startswith('outlook_'):
        from select_outlook import Controller
        return Controller(name)
    if name.startswith(('peer_','peerfix_')):
        from library_skill import Controller
        return Controller(name)
    if name.startswith('relief_'):
        from relief import Controller
        return Controller(name)
    if name.startswith(('prefer_','fresh_prefer_')):
        from prefer_policy import Controller
        return Controller(name)
    if name.startswith('world_'):
        from world_policy import Controller
        return Controller(name)
    if name.startswith('evo_'):
        from transfer import Controller
        return Controller(name)
    if name.startswith('timing_'):
        from timing_tree import Controller
        return Controller(name)
    if name.startswith('pulse_'):
        from pulse import Controller
        return Controller(name)
    if name.startswith('part_'):
        from partial_policy import Controller
        return Controller(name)
    if name.startswith('joint_'):
        from swarm_policy import Controller
        return Controller(name)
    return original(name)
policy.make_policy=choose
def one(job):
    with ExitStack() as stack:
        files=[stack.enter_context((HERE/'tmp'/f'slot_{i}').open('a+')) for i in range(7)]
        while True:
            for f in files:
                try:fcntl.flock(f,fcntl.LOCK_EX|fcntl.LOCK_NB)
                except BlockingIOError:continue
                return native.run(job)
            time.sleep(.15)
def batch(split,arms,start,end):
    jobs=[(split,a,i) for i in range(start,end) for a in arms.split(',') if not (native.gpath(split,a,i)/'result.json').exists()]
    with ProcessPoolExecutor(7) as p:list(p.map(one,jobs,chunksize=1))
if __name__=='__main__':
    if sys.argv[1]=='prepare':
        cfg=native.load_config(5,'zerg');cfg['unit_balance']='native'
        for name,n,seed in [('D',80,272800000),('V',96,272801000),('X',96,272802000)]:
            path=native.manifest(name);m=native.generate_manifest(cfg,n,seed);native.validate_manifest(m)
            if path.exists():assert native.read(path)==m
            else:native.put(path,m)
    else:batch(sys.argv[1],sys.argv[2],int(sys.argv[3]),int(sys.argv[4]))
