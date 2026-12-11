"""Additional paired training examples, sampled by observed strong-rule outcome only in fitting scenes."""
from concurrent.futures import ThreadPoolExecutor
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys
import time

HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(HERE.parent))
from collect import NATIVE, OLD, ROOT, digest, generate_manifest, get_game, label, read, validate_manifest, write


def held(seed):
    return int(hashlib.sha256(f'scene-split-v1-{seed}'.encode()).hexdigest()[:12],16)%5==0


def include(seed,step,full,strong_joint):
    if full or not strong_joint:return True,1.
    key=f'strong-positive-sampling-v1:{seed}:{step}'
    return int(hashlib.sha256(key.encode()).hexdigest()[:12],16)%2==0,.5


def prepare():
    path=HERE/'manifest.json'
    if path.exists():return
    env=read(OLD/'evaluation/development_manifest.json')['env_args']
    spec=generate_manifest(env,320,86310000);validate_manifest(spec)
    compare=read(HERE.parent/'manifest.json')['episodes']+read(OLD/'evaluation/development_manifest.json')['episodes']
    for key in ('sha256','sc2_seed'):
        ext={x[key] for x in spec['episodes']};assert len(ext)==320 and ext.isdisjoint(y[key] for y in compare)
    write(path,spec)
    write(HERE/'protocol.json',dict(master=86310000,n=320,manifest_sha256=digest(path),
        stage='expansion only; not R001 training',full_sampling='first 64 and frozen hash-holdout scenes; all actions of every multi-route opportunity',
        fit_sampling='Strong baseline joint failure: include 1. Strong success: deterministic 1/2 sample via independent seed+step hashing, include all legal improving actions. Inverse probability weights supplied. Reference traces contain all opportunities, included and excluded.',
        continuation='same full strong P1 opponent and team controller as primary data, run to natural terminal',
        parent_collector_sha256=digest(HERE.parent/'collect.py'),frozen_expansion_sha256=digest(Path(__file__))))


def one(n):
    m=read(HERE/'manifest.json');sc=m['episodes'][n-1];seed=sc['sc2_seed'];base=HERE/'games'/str(seed); dest=HERE/'shards'/f'{seed}.json.gz'
    if dest.exists():return
    rec,rows=get_game(base/'reference',m,sc);ref=dict(rows=rows,episode=rec['episode']); full=n<=64 or held(seed)
    selected=[]; sampling=[]
    for w in rec['windows']:
        t=w['step']; reference=label(rows,t,rec['episode'],base/'reference')
        admitted,prob=include(seed,t,full,reference['joint'])
        sampling.append(dict(step=t,lower=w['lower'],strong=w['strong'],strong_joint=reference['joint'],strong_alive4=reference['alive4'],
                             included=admitted,selection_probability=prob))
        if not admitted:continue
        outcomes={w['strong']:reference}
        for a in w['lower']:
            if a==w['strong']: continue
            folder=base/f'step-{t:03d}-action-{a}'
            receipt,branch=get_game(folder,m,sc,anchor=t,action=a,ref=ref)
            outcomes[a]=label(branch,t,receipt['episode'],folder)
        w['branches']=outcomes;w['selection_probability']=prob;w['weight']=1/prob;w['sample_weight']=1/prob;selected.append(w)
    write(dest,dict(schema=1,source='expanded_train',scene=n,seed=seed,scenario_sha=sc['sha256'],initialization_sha256=rec['episode']['initial_state_sha256'],
         opportunities=selected,sampling_frame=sampling,whole_scene=full,fitting_validation_scene=held(seed),baseline_steps=len(rows),baseline_outcome=rec['episode']['outcome'],
         baseline_receipt=str((base/'reference/receipt.json.gz').relative_to(HERE.parent)),protocol_sha256=digest(HERE/'protocol.json')))


def dispatch(n):
    logs=HERE/'logs';logs.mkdir(exist_ok=True); logfile=logs/f'{n:03d}.log'
    for try_index in range(5):
        with logfile.open('a') as stream:
            proc=subprocess.run([str(NATIVE),str(Path(__file__).resolve()),'one',str(n)],cwd=ROOT,
              env=dict(os.environ,OPENBLAS_NUM_THREADS='1',OMP_NUM_THREADS='1',MKL_NUM_THREADS='1',PYTHONDONTWRITEBYTECODE='1'),
              stdout=stream,stderr=subprocess.STDOUT)
        if not proc.returncode:return
        tail=logfile.read_text(errors='replace')[-3500:]
        if not any(k in tail.lower() for k in ['failed to connect','websocket','portfinder','connection refused','connection reset','timed out','nofreeport','no free ports']):
            raise RuntimeError(f'{n}: {tail}')
        time.sleep(1+try_index)
    raise RuntimeError(f'{n}: {logfile.read_text(errors="replace")[-1700:]}')

if __name__=='__main__':
    op=sys.argv[1]
    if op=='init':prepare()
    elif op=='one':one(int(sys.argv[2]))
    elif op=='batch':
        start,last,workers=map(int,sys.argv[2:5]);
        with ThreadPoolExecutor(max_workers=workers) as executor:
            for _ in executor.map(dispatch,range(start,last+1)):pass
