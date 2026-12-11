"""Run the prospectively specified 300-game two-arm confirmation. Each episode creates a new seeded game."""
from concurrent.futures import ProcessPoolExecutor
from contextlib import contextmanager
import os
import sys
from runner import HERE,OLD,BASE,native,job,SPLITS
from bridge.scenarios import generate_manifest,validate_manifest
from pysc2.run_configs.platforms import Linux
from bridge.environment import ReplayableEnv
STAGES=('confirmA','confirmB','confirmC')
ARMS=(BASE,'combined')

def preregister():
    m=native.read(native.manifest('learn'))
    taken=set();hashes=set()
    for directory in (HERE/'manifests',OLD/'manifests',HERE.parents[1]/'races_20261121/protoss/manifests'):
        for p in directory.glob('*.json'):
            if p.stem in STAGES:continue
            for e in native.read(p)['episodes']:
                taken.add(e['sc2_seed']);hashes.add(e['sha256'])
    for j,s in enumerate(STAGES):
        generated=generate_manifest(m['env_args'],100,283300000+1000*j)
        validate_manifest(generated)
        for ep in generated['episodes']:
            assert ep['sc2_seed'] not in taken and ep['sha256'] not in hashes
            taken.add(ep['sc2_seed']);hashes.add(ep['sha256'])
        native.write(native.manifest(s),generated)
    native.write(HERE/'confirmation_protocol.json',dict(arms=list(ARMS),planned_before_pilot_outcomes=True,selection='regardless of 24 pilot outcomes compare only the original incumbent and the identically frozen combined arm',manifest={s:native.sha(native.manifest(s)) for s in STAGES},runner_sha=native.sha(HERE/'confirmation.py')))

@contextmanager
def reuse():
    # Each TeamMatch constructor builds new controllers, environment, seeded CreateGame, join and replay.
    launch=Linux.start;close=ReplayableEnv.close;process=[]
    def start(obj,*args,**kwargs):
        if not process:process.append(launch(obj,*args,**kwargs))
        return process[0]
    def leave(wrapper):
        wrapper.env._sc2_proc=None
    Linux.start=start;ReplayableEnv.close=leave
    try:yield
    finally:
        Linux.start=launch;ReplayableEnv.close=close
        if process:process[0].close()

def batch(jobs):
    freeze=native.read(HERE/'freeze.json')
    protocol=native.read(HERE/'confirmation_protocol.json')
    assert protocol['runner_sha']==native.sha(HERE/'confirmation.py')
    assert all(native.sha(native.arm_path(a))==freeze['arms'][a] for a in ARMS)
    with reuse():
        for item in jobs:
            s,a,i=item
            assert protocol['manifest'][s]==native.sha(native.manifest(s))
            job(item)
    return len(jobs)

def parity():
    # Regenerate two already completed development episodes under a warm process. Do not access pilot labels.
    import gzip,json
    with reuse():
        for i in (5,21):
            src=OLD/'games/learn'/BASE/f'{i:03}'
            ref=src/str(native.read(src/'completion.json')['attempt'])
            d=HERE/'parity'/str(i);d.mkdir(parents=True,exist_ok=True)
            if not (d/'result.json').exists():
                native.one('learn',BASE,i,d)
            with gzip.open(ref/'trace.jsonl.gz','rt') as x,gzip.open(d/'trace.jsonl.gz','rt') as y:assert x.read()==y.read()
            x=native.read(ref/'result.json')['episode'];y=native.read(d/'result.json')['episode']
            assert all(x[k]==y[k] for k in ('initial_state_sha256','outcome','steps','sc2_seed'))
    native.write(HERE/'parity_report.json',dict(fully_equal_development_traces=[5,21],same_seeded_game=True))

def run():
    assert (HERE/'parity_report.json').exists()
    jobs=[(s,a,i) for i in range(1,101) for s in STAGES for a in ARMS if not (native.home(s,a,i)/'complete.json').exists()]
    chunks=[jobs[j:j+5] for j in range(0,len(jobs),5)]
    with ProcessPoolExecutor(7) as pool:
        count=0
        for n in pool.map(batch,chunks):
            count+=n
            if count%50==0:print('completed',count,flush=True)
    print('complete')
if __name__=='__main__':
    {'preregister':preregister,'parity':parity,'run':run}[sys.argv[1]]()
