"""Execute genuine game branches and preserve public-state prefix identity."""
import argparse,hashlib,gzip,json,os,sys
from concurrent.futures import ProcessPoolExecutor,as_completed
from contextlib import redirect_stderr,redirect_stdout
from pathlib import Path
from collections import Counter
HERE=Path(__file__).resolve().parent
ROOT=HERE.parents[3]
ART=ROOT/'artifacts'
CYCLE=ART/'cycle_20261122/protoss'
OLD=ART/'dual_track_20261122/protoss'
sys.dont_write_bytecode=True
sys.path.insert(0,str(HERE))
from choices import ARMS,first_window,action
sys.path.insert(0,str(OLD))
import runner
from confirmation import reuse
from bridge.scenarios import generate_manifest,validate_manifest
n=runner.native
n.HERE=HERE
os.environ['TMPDIR']=str(HERE/'tmp')
BASE='giant_cover_switch'
def frames(p):
    with gzip.open(p,'rt') as f:return [json.loads(x) for x in f]
def original(r):return ROOT/r['path']
def initialize():
    for folder in ('tmp','manifests','arms','games'): (HERE/folder).mkdir(exist_ok=True)
    n.write(n.arm_path(BASE),n.read(OLD/'arms'/(BASE+'.json')))
    for s in ('dev','learn','check','fresh'):n.write(n.manifest(s),n.read(CYCLE/'manifests'/(s+'.json')))
    previous=n.read(HERE.parent/'all_openings.json')
    old={r['initial'] for r in previous};oldseeds={r['seed'] for r in previous}
    cfg=n.read(n.manifest('learn'))['env_args']
    for num,s in enumerate(['valid1','valid2','valid3']):
        target=n.manifest(s)
        if target.exists():m=n.read(target)
        else:m=generate_manifest(cfg,40,295400000+num*1000);n.write(target,m)
        validate_manifest(m);assert not oldseeds & {e['sc2_seed'] for e in m['episodes']}
    spec=[]
    for row in previous:
        if row['role']!='development':continue
        base=ROOT/row['path'];t=frames(base.with_name('trace.jsonl.gz'))
        match=next((v for f in t if (v:=first_window(f))),None)
        if match is None:continue
        branches={}
        for arm in ARMS[1:]:
            step=match['step']+int(arm[5])
            if step>len(t):continue
            pair=action(t[step-1],match,int(arm[1]),int(arm[3]))
            if pair and t[step-1]['actions'][pair[0]]!=pair[1]:
                branches[arm]=[step,*pair]
        spec.append(dict(seed=row['seed'],outcome=row['outcome'],scene=n.read(base)['scene'],split=row['split'],path=row['path'],anchor=match,branches=branches))
    n.write(HERE/'train_spec.json',spec)
    meta=dict(task='one action in the first public 2-4 survivor window, two shooters x two common targets x now/one beat later',
              variants=ARMS,support='both actors can legally reach both game targets on entry; choose once per game, fixed bindings on delay',
              training='all historical development openings with an opportunity; wins, draws and losses included; never fit historical formal or test labels',
              count=len(spec),training_outcomes=dict(Counter(r['outcome'] for r in spec)),required_native_branches=sum(len(r['branches']) for r in spec),
              identity='If chosen intervention is unavailable or already the incumbent action at the bound step, same deterministic controller/source, no change now or later. Fresh parity controls separately replayed.',
              validation='three unopened natural blocks of 40, entire blocks without opportunity included; incumbent, shallow tree, best global fixed action; no adjustment from these outcomes; exact paired result',
              learning='candidate tree max depth 3, min 12 openings per leaf, split requires penalized improvement; leave one development panel out; compare static and fallback')
    n.write(HERE/'protocol.json',meta)
    for a in ARMS:register(a)
    print(meta,flush=True)
def register(a):
    lock=n.read(n.arm_path(BASE));lock['module']=str((HERE/'actor.py').relative_to(ROOT));lock['variant']=a
    for f in ('actor.py','choices.py')+(('tree.json',) if a=='learned' else ()):
        lock['sources'].update(n.frozen(HERE/f))
    n.write(n.arm_path(a),lock);n.verify(lock['sources'])
def game_dir(s,a,i):
    return HERE/'games'/s/a/f'{i:03}'
def run_batch(jobs):
    with reuse():
        for s,a,i in jobs:
            home=game_dir(s,a,i)
            if (home/'complete.json').is_file():continue
            attempt=1
            while (home/str(attempt)).exists():attempt+=1
            out=home/str(attempt);out.mkdir(parents=True)
            with (out/'log').open('w') as f,redirect_stdout(f),redirect_stderr(f):n.one(s,a,i,out)
            n.write(home/'complete.json',dict(attempt=attempt,sha=n.sha(out/'result.json')))
    return len(jobs)
def dispatch(jobs):
    pending=[j for j in jobs if not (game_dir(*j)/'complete.json').is_file()]
    print('pending',len(pending),flush=True)
    groups=[pending[i:i+10] for i in range(0,len(pending),10)]
    done=0
    with ProcessPoolExecutor(6) as pool:
        futures=[pool.submit(run_batch,g) for g in groups]
        for future in as_completed(futures):
            done+=future.result()
            if done%50==0 or done==len(pending):print(done,'/',len(pending),flush=True)
def training():
    rows=n.read(HERE/'train_spec.json');jobs=[]
    for i,r in enumerate(rows):
        jobs.extend((r['split'],a,r['scene']) for a in r['branches'])
        if i%13==0:jobs.append((r['split'],'control',r['scene']))
    dispatch(jobs)
def validation():
    receipt=n.read(HERE/'validation_lock.json'); arms=[BASE,'learned',receipt['static']]
    for a in arms:assert n.sha(n.arm_path(a))==receipt['arm_sha'][a]
    for s in receipt['panels']:assert n.sha(n.manifest(s))==receipt['panels'][s]
    dispatch([(s,a,i) for i in range(1,41) for s in receipt['panels'] for a in dict.fromkeys(arms)])
if __name__=='__main__':
    if sys.argv[1]=='init':initialize()
    if sys.argv[1]=='train':training()
    if sys.argv[1]=='validation':validation()
    if sys.argv[1]=='smoke':
        r=next(r for r in n.read(HERE/'train_spec.json') if r['branches'])
        dispatch([(r['split'],next(iter(r['branches'])),r['scene'])])
