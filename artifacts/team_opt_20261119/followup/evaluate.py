"""Prospective independent replication of a new development hypothesis."""
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime
from collections import Counter
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys

HERE=Path(__file__).resolve().parent;STUDY=HERE.parent;FIRST=STUDY/'eval'
sys.path.insert(0,str(FIRST));import run, report as analysis
from run import ROOT,ADAPTER,NATIVE,OLD,pins,read,sha,utc,verify,write
run.native.HERE=HERE
analysis.HERE=HERE
arm_path,home,manifest=run.arm_path,run.home,run.manifest
SIZES={'D1':64,'D2':64,'C':128,'D3':128,'E':200,'F':200}
SEEDS={'D3':114100000,'E':114200000,'F':114300000}

def link(file,dest):
    dest.parent.mkdir(parents=True,exist_ok=True)
    if not dest.is_symlink():dest.symlink_to(os.path.relpath(file,dest.parent))
    assert dest.resolve()==file.resolve()

def prepare():
    sys.path.insert(0,str(ADAPTER))
    from bridge.scenarios import generate_manifest,validate_manifest
    timing=ROOT/'artifacts/timing_cycle_20261119'
    history=read(timing/'evaluation/history.json')
    for p in [*(timing/'data').rglob('*manifest*.json'),*(timing/'evaluation/manifests').glob('*.json'),*(OLD/'manifests').glob('*.json'),*(FIRST/'manifests').glob('*.json')]:
        if read(p).get('episodes'):history.update(pins(p))
    seeds,configs=set(),set()
    for filename in history:
        for r in read(ROOT/filename)['episodes']:
            seeds.add(r['sc2_seed']);configs.add(r['sha256'])
    config=read(FIRST/'protocol.json')['env']
    for k,new_seed in SEEDS.items():
        m=generate_manifest(config,SIZES[k],new_seed);validate_manifest(m)
        for r in m['episodes']:
            assert r['sha256'] not in configs and r['sc2_seed'] not in seeds
            seeds.add(r['sc2_seed']);configs.add(r['sha256'])
        write(manifest(k),m)
    link(FIRST/'arms/split_muster.json',arm_path('split_muster'))
    for d in ['D1','D2','C']:
        link(FIRST/'manifests'/f'{d}.json',manifest(d))
        link(FIRST/'games'/d/'split_muster',HERE/'games'/d/'split_muster')
    write(HERE/'protocol.json',dict(utc=utc(),sizes=SIZES,manifest={k:sha(manifest(k)) for k in SIZES},
        prior_manifests=len(history),sources=pins(Path(__file__).resolve(),FIRST/'run.py',FIRST/'report.py',OLD/'native.py',OLD/'team_match.py',OLD/'results.py'),
        gate='One new mechanism from D1/D2/C development trajectory audit, requiring net wins strictly positive in D1+D2, C, D3, pooled net >=6 over all 384. E/F stay unopened until a single candidate and its D3 provenance qualify. Stronger claim requires positive pooled gain with two-sided exact McNemar p<0.025 across 400 fresh pairs. No first-confirmation trajectories for proposal.'))

def register(arm,name,*deps):
    src=STUDY/name
    sources={**read(arm_path('split_muster'))['sources'],**pins(src,*[STUDY/v for v in deps])}
    verify(sources);write(arm_path(arm),dict(module=str(src.relative_to(ROOT)),variant=arm,sources=sources))

def guard(split,arm):
    p=read(HERE/'protocol.json');verify(p['sources']);assert p['manifest'][split]==sha(manifest(split))
    verify(read(arm_path(arm))['sources'])
    if split in ('E','F'):
        lock=read(HERE/'selected.json');assert arm in ('split_muster',lock['arm']) and lock['arm_sha']==sha(arm_path(lock['arm']))

def dispatch(job):
    split,arm,i=job;root=home(split,arm,i)
    if (root/'completion.json').exists():return
    for _ in range(5):
        num=1
        while (root/str(num)).exists():num+=1
        f=root/str(num);f.mkdir(parents=True);start=utc()
        with (f/'log.txt').open('x') as logfile:
            rc=subprocess.run([NATIVE,__file__,'one',split,arm,str(i),f],cwd=ROOT,env=dict(os.environ,SC2PATH=str(ROOT/'StarCraftII'),OPENBLAS_NUM_THREADS='1',OMP_NUM_THREADS='1',MKL_NUM_THREADS='1',PYTHONDONTWRITEBYTECODE='1'),stdout=logfile,stderr=subprocess.STDOUT).returncode
        write(f/'exit.json',dict(code=rc,started=start,finished=utc()))
        if rc==0:write(root/'completion.json',dict(attempt=num,sha=sha(f/'result.json')));return
        tail=(f/'log.txt').read_text(errors='replace')[-3000:]
        if not any(t in tail.lower() for t in ('socket','port','connection','timed out','sc2 instance already exited')):raise RuntimeError(tail)
    raise RuntimeError(tail)
def batch(splits,arms,workers):
    jobs=[]
    for s in splits.split(','):
        for arm in arms.split(','):guard(s,arm)
        jobs.extend((s,a,i) for i in range(1,SIZES[s]+1) for a in arms.split(','))
    with ThreadPoolExecutor(max_workers=int(workers)) as pool:
        for _ in pool.map(dispatch,jobs):pass
    print('completed',len(jobs),splits,arms,flush=True)

def report(scope,arm):
    analysis.guard=guard
    keys={'development':['D1','D2','C','D3'],'confirmation':['E','F']}.get(scope,[scope])
    pool=[];folder=HERE/'reports'/arm
    for k in keys:
        values=analysis.paired(k,arm)
        write(folder/f'{k}_pairs.json',values);pool.extend(values)
    summary=analysis.comparison(pool);summary['strata']={}
    for key,fn in [('split',lambda r:r['split']),('layout_colossus',lambda r:f"{r['layout']}_{r['has_colossus']}")]:
        summary['strata'][key]={v:analysis.comparison([r for r in pool if fn(r)==v]) for v in sorted({fn(r) for r in pool})}
    if scope=='development':
        groups=summary['strata']['split'];ns=[groups['D1']['net']+groups['D2']['net'],groups['C']['net'],groups['D3']['net']]
        summary['dev_gate']=min(ns)>0 and sum(ns)>=6
    if scope=='confirmation':summary['independent_gate']=summary['net']>0 and summary['mcnemar_two_sided']<.025
    write(folder/f'{scope}.json',summary)
    print(arm,scope,summary['baseline'],summary['candidate'],'gained/lost',summary['gained'],summary['lost'],flush=True)

def release(arm):
    path=HERE/'reports'/arm/'development.json'
    assert read(path)['dev_gate']
    write(HERE/'selected.json',dict(utc=utc(),arm=arm,arm_sha=sha(arm_path(arm)),dev_sha=sha(path),protocol=sha(HERE/'protocol.json')))
def seal(arm):
    lock=read(HERE/'selected.json');t=datetime.fromisoformat(lock['utc'])
    codes=Counter();digest=hashlib.sha256();completed=0
    for s in ('E','F'):
        for i in range(1,SIZES[s]+1):
            for a in ('split_muster',arm):
                root=home(s,a,i);receipt=read(root/'completion.json');f=root/str(receipt['attempt'])
                assert receipt['sha']==sha(f/'result.json')
                x=read(f/'exit.json');assert x['code']==0 and datetime.fromisoformat(x['started'])>=t
                for e in root.glob('*/exit.json'):codes[read(e)['code']]+=1
                digest.update((sha(root/'completion.json')+receipt['sha']).encode());completed+=1
    summary=HERE/'reports'/arm/'confirmation.json';assert read(summary)['n']==400 and completed==800
    write(summary.parent/'confirmation_seal.json',dict(complete_games=completed,complete_pairs=400,attempt_codes=codes,ordered_hash=digest.hexdigest(),sources=pins(summary,HERE/'selected.json',HERE/'protocol.json')))
if __name__=='__main__':
    op,*a=sys.argv[1:]
    if op=='one':
        s,arm,i,folder=a;guard(s,arm);run.native.one(s,arm,int(i),Path(folder))
    else:{'prepare':prepare,'register':register,'report':report,'release':release,'batch':batch,'seal':seal}[op](*a)
