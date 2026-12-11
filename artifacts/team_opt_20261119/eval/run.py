"""Native matched evaluation on disjoint maps with split_muster as the incumbent."""
import argparse
from concurrent.futures import ThreadPoolExecutor
import json
import os
from pathlib import Path
import subprocess
import sys

HERE = Path(__file__).resolve().parent
STUDY = HERE.parent
ROOT = STUDY.parents[1]
OLD = ROOT / 'artifacts/team_tactics_20261119/eval'
sys.path.insert(0, str(OLD))
import native
from native import ADAPTER, NATIVE, read, sha, utc, verify, write
native.HERE = HERE
native.STUDY = STUDY
SIZES = {'D1':64,'D2':64,'A':200,'B':200}
SEEDS = {'D1':112100000,'D2':112200000,'A':112300000,'B':112400000}
native.SIZES = SIZES
arm_path, home, manifest = native.arm_path,native.home,native.manifest
def pins(*paths):
    return {str(p.relative_to(ROOT)):sha(p) for p in paths}

def prepare():
    sys.path.insert(0, str(ADAPTER))
    from bridge.scenarios import generate_manifest,validate_manifest
    ref=read(OLD/'protocol.json')['env']
    timing=ROOT/'artifacts/timing_cycle_20261119'
    history=read(timing/'evaluation/history.json')
    for p in [*(timing/'data').rglob('*manifest*.json'),*(timing/'evaluation/manifests').glob('*.json'),*(OLD/'manifests').glob('*.json')]:
        if read(p).get('episodes'):history.update(pins(p))
    seeds,scenarios=set(),set()
    for name in history:
        for ep in read(ROOT/name)['episodes']:
            seeds.add(ep['sc2_seed']);scenarios.add(ep['sha256'])
    for split,n in SIZES.items():
        m=generate_manifest(ref,n,SEEDS[split]);validate_manifest(m)
        for ep in m['episodes']:
            assert ep['sc2_seed'] not in seeds and ep['sha256'] not in scenarios
            seeds.add(ep['sc2_seed']);scenarios.add(ep['sha256'])
        write(manifest(split),m)
    old_lock=OLD/'arms/split_muster.json'
    basis=read(old_lock); verify(basis['sources'])
    basis['sources'].update(pins(old_lock,Path(__file__).resolve(),OLD/'native.py',OLD/'team_match.py'))
    write(arm_path('split_muster'),basis)
    write(HERE/'protocol.json',dict(utc=utc(),env=ref,sizes=SIZES,
        manifest_hashes={s:sha(manifest(s)) for s in SIZES},prior_manifests=len(history),
        primary='paired full-game win delta versus frozen split_muster on A+B. All selected and baseline games complete, seed, initial-state, actions and replay verified. Paired bootstrap CI 95% (by entire scene), exact two-sided McNemar. Promote for net positive with p < 0.05; note absolute 70% in each 200 baseline-referenced batch separately. One candidate release.',
        baseline=sha(arm_path('split_muster'))))
def register(arm,filename,variant,*deps):
    src=STUDY/filename
    sources={**read(arm_path('split_muster'))['sources'],**pins(src,*[STUDY/d for d in deps])}
    verify(sources)
    write(arm_path(arm),dict(variant=variant,module=str(src.relative_to(ROOT)),sources=sources))

def guard(split,arm):
    assert split in SIZES
    assert sha(manifest(split))==read(HERE/'protocol.json')['manifest_hashes'][split]
    verify(read(arm_path(arm))['sources'])
    if split in ('A','B') and arm!='split_muster':
        selected=read(HERE/'selected.json')
        assert selected['arm']==arm and selected['arm_sha']==sha(arm_path(arm))

def release(arm):
    dev=HERE/'reports'/arm/'development.json'
    assert read(dev)['n']==128
    write(HERE/'selected.json',dict(arm=arm,arm_sha=sha(arm_path(arm)),utc=utc(),
        development=sha(dev),manifests={k:sha(manifest(k)) for k in SIZES}))

def dispatch(job):
    split,arm,i=job;folder=home(split,arm,i)
    if (folder/'completion.json').exists():return
    for _ in range(5):
        attempt=1
        while (folder/str(attempt)).is_dir():attempt+=1
        path=folder/str(attempt);path.mkdir(parents=True);start=utc()
        with (path/'log.txt').open('x') as log:
            proc=subprocess.run([NATIVE,__file__,'one',split,arm,str(i),path],cwd=ROOT,
                env=dict(os.environ,SC2PATH=str(ROOT/'StarCraftII'),OPENBLAS_NUM_THREADS='1',OMP_NUM_THREADS='1',MKL_NUM_THREADS='1',PYTHONDONTWRITEBYTECODE='1'),
                stdout=log,stderr=subprocess.STDOUT)
        write(path/'exit.json',dict(code=proc.returncode,started=start,finished=utc()))
        if not proc.returncode:
            write(folder/'completion.json',dict(attempt=attempt,sha=sha(path/'result.json')));return
        tail=(path/'log.txt').read_text(errors='replace')[-3000:]
        if not any(s in tail.lower() for s in ('timed out','socket','connection','port','sc2 instance already exited')):raise RuntimeError(tail)
    raise RuntimeError(tail)

def batch(splits,arm_ids,workers):
    jobs=[]
    for split in splits.split(','):
        arms=arm_ids.split(',')
        for a in arms:guard(split,a)
        jobs.extend((split,a,i) for i in range(1,SIZES[split]+1) for a in arms)
    with ThreadPoolExecutor(max_workers=int(workers)) as pool:
        for i,_ in enumerate(pool.map(dispatch,jobs),1):
            if i%100==0:print(i,'/',len(jobs),flush=True)
    print('complete',len(jobs),flush=True)

if __name__=='__main__':
    action,*args=sys.argv[1:]
    if action=='one':
        split,arm,i,folder=args
        guard(split,arm);native.one(split,arm,int(i),Path(folder))
    else:{'prepare':prepare,'register':register,'batch':batch,'release':release}[action](*args)
