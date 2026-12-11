"""Frozen per-game native SC2 evaluation. Each scene recreates controllers and game."""
import argparse
from concurrent.futures import ProcessPoolExecutor,as_completed
import gzip
import json
import os
from pathlib import Path
import sys
import time

HERE=Path(__file__).resolve().parent
ROOT=HERE.parents[2]
OLD=ROOT/'artifacts/dual_track_20261122/protoss'
sys.dont_write_bytecode=True
sys.path.insert(0,str(OLD))
import runner
from confirmation import reuse
from bridge.scenarios import generate_manifest,validate_manifest
n=runner.native
runner.HERE=n.HERE=HERE
os.environ['TMPDIR']=str(HERE/'tmp')
BASE='giant_cover_switch'
stages={**{f'train{i+1}':(295100000+i*1000,24) for i in range(3)},
        **{f'valid{i+1}':(295200000+i*1000,24) for i in range(3)},
        **{f'test{i+1}':(295300000+i*1000,100) for i in range(3)}}

def init():
    for path in ('arms','games','manifests','tmp','freezes'):
        (HERE/path).mkdir(exist_ok=True)
    n.write(n.arm_path(BASE),n.read(OLD/'arms'/f'{BASE}.json'))
    n.verify(n.read(n.arm_path(BASE))['sources'])
    config=n.read(OLD/'manifests/learn.json')['env_args']
    seen=set(); scenes=set()
    def key(ep): return json.dumps(ep['episode_config'],sort_keys=True)
    for d in [OLD/'manifests',ROOT/'artifacts/cycle_20261122/protoss/manifests',ROOT/'artifacts/races_20261121/protoss/manifests']:
        for p in d.glob('*.json'):
            for e in n.read(p)['episodes']:
                seen.add(e['sc2_seed']);scenes.add(key(e))
    for s,(seed,count) in stages.items():
        m=generate_manifest(config,count,seed);validate_manifest(m)
        for e in m['episodes']:
            assert e['sc2_seed'] not in seen and key(e) not in scenes
            seen.add(e['sc2_seed']);scenes.add(key(e))
        n.write(n.manifest(s),m)
    n.write(n.manifest('parity'),n.read(OLD/'manifests/confirmA.json'))
    n.write(HERE/'protocol.json',dict(baseline=BASE,panels=stages,public_inputs=True,
            maps={s:n.sha(n.manifest(s)) for s in stages},primary='frozen deployment absolute wins >=285/300, paired incumbent on identical scenes. Final labels excluded from fitting; subsequent final panels must be fresh.',training='new whole-game paired labels; tree may only select using public opening parameters',native_runner=n.sha(OLD/'runner.py')))

def register(name,module,variant,deps):
    path=Path(module).resolve()
    sources=n.read(n.arm_path(BASE))['sources'].copy()
    for p in [path,*[Path(p).resolve() for p in deps]]: sources.update(n.frozen(p))
    n.write(n.arm_path(name),dict(module=str(path.relative_to(ROOT)),variant=variant,sources=sources))
    n.verify(sources)

def batch(jobs):
    with reuse():
        for j in jobs: runner.job(j)
    return len(jobs)

def play(splits,arms,workers,start,end,freeze):
    entries=[]
    for s in splits:
        if s.startswith(('valid','test')) and not freeze:raise ValueError('provide the preregistration lock')
        if freeze:
            lock=n.read(HERE/'freezes'/(freeze+'.json'))
            assert s in lock['panels'] and lock['panels'][s]==n.sha(n.manifest(s))
        for a in arms:
            lock_sha=n.sha(n.arm_path(a))
            if freeze:assert lock['arms'][a]==lock_sha
            n.verify(n.read(n.arm_path(a))['sources'])
        for i in range(start,min(end,len(n.read(n.manifest(s))['episodes']))+1):
            for a in arms:
                if not (n.home(s,a,i)/'complete.json').is_file():entries.append((s,a,i))
    print(f'pending {len(entries)}',flush=True)
    if not entries:return
    groups=[entries[i:i+5] for i in range(0,len(entries),5)]
    with ProcessPoolExecutor(min(workers,len(groups))) as pool:
        pending={pool.submit(batch,chunk):chunk for chunk in groups}
        for f in as_completed(pending):f.result()

def parity():
    for i in (1,42,70):
        p=n.home('parity',BASE,i);q=OLD/'games'/'confirmA'/BASE/f'{i:03}'
        p=p/str(n.read(p/'complete.json')['attempt'])
        q=q/str(n.read(q/'complete.json')['attempt'])
        with gzip.open(p/'trace.jsonl.gz') as new,gzip.open(q/'trace.jsonl.gz') as old:
            assert new.read()==old.read()
    n.write(HERE/'parity.json',dict(scenes=[1,42,70],all_public_trace_bytes_equal=True))

if __name__=='__main__':
    cmd=sys.argv[1]
    if cmd=='init':init()
    if cmd=='register': register(sys.argv[2],sys.argv[3],sys.argv[4],sys.argv[5:])
    if cmd=='parity':
        for i in (1,42,70):play(['parity'],[BASE],1,i,i,None)
        parity()
    if cmd=='play':
        play(sys.argv[2].split(','),sys.argv[3].split(','),int(sys.argv[4]),int(sys.argv[5]),int(sys.argv[6]),sys.argv[7] if len(sys.argv)>7 else None)
    if cmd=='freeze':
        name,ss,aas=sys.argv[2:5];n.write(HERE/'freezes'/(name+'.json'),dict(panels={s:n.sha(n.manifest(s)) for s in ss.split(',')},arms={a:n.sha(n.arm_path(a)) for a in aas.split(',')},frozen=n.utc()))
