"""Execute and verify predeclared native Protoss panels in this study directory only."""
from concurrent.futures import ProcessPoolExecutor
from contextlib import redirect_stdout, redirect_stderr
from pathlib import Path
import gzip
import json
import os
import sys
import traceback

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
OLD = ROOT / 'artifacts/cycle_20261122/protoss'
sys.dont_write_bytecode = True
for name in ('OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS', 'OMP_NUM_THREADS'):
    os.environ[name] = '1'
os.environ['SC2PATH'] = str(ROOT/'StarCraftII')
os.environ['TMPDIR'] = str(HERE/'tmp')
os.environ['PYTHONDONTWRITEBYTECODE'] = '1'
sys.path.insert(0, str(ROOT/'artifacts/team_tactics_20261119/eval'))
import native
native.HERE = HERE
sys.path.insert(0, str(native.ADAPTER))
BASE = 'giant_cover_switch'
SPLITS = ('A','B','C')

def initialize():
    from bridge.scenarios import generate_manifest, validate_manifest
    for name in ('tmp','arms','manifests','games'):
        (HERE/name).mkdir(exist_ok=True)
    native.write(native.arm_path(BASE), native.read(OLD/'arms'/f'{BASE}.json'))
    learn = native.read(OLD/'manifests/learn.json')
    native.write(native.manifest('learn'), learn)
    seen = set()
    hashes = set()
    for root in (OLD/'manifests',ROOT/'artifacts/races_20261121/protoss/manifests'):
        for path in root.glob('*.json'):
            for entry in native.read(path)['episodes']:
                seen.add(entry['sc2_seed'])
                hashes.add(entry['sha256'])
    for j,split in enumerate(SPLITS):
        m = generate_manifest(learn['env_args'],8,282300000+1000*j)
        validate_manifest(m)
        for e in m['episodes']:
            assert e['sc2_seed'] not in seen and e['sha256'] not in hashes
            seen.add(e['sc2_seed']); hashes.add(e['sha256'])
        native.write(native.manifest(split),m)
    native.write(HERE/'protocol.json',dict(baseline=BASE,formal={s:native.sha(native.manifest(s)) for s in SPLITS},development='learn first 24 vs archived giant_cover_switch for skill revisions; tree learns only prior paired D/V/X/Y/learn and check/fresh development. All formal labels excluded.',primary='native wins/all 24 paired games; research pilot only',variants=['initiative','dispatch','combined'],version=1))

def register(arm):
    own=native.read(native.arm_path(BASE))['sources'].copy()
    for dep in ('protected_quorum','duo_chain'):
        own.update(native.read(OLD/'arms'/f'{dep}.json')['sources'])
    for name in ('runner.py','policy.py','features.py'):
        own.update(native.frozen(HERE/name))
    if arm in ('dispatch','combined'):
        own.update(native.frozen(HERE/'tree.json'))
        own.update(native.frozen(HERE/'fit_tree.py'))
    if arm in ('initiative','combined'):
        own.update(native.frozen(HERE/'skill.json'))
    native.write(native.arm_path(arm),dict(module=str((HERE/'policy.py').relative_to(ROOT)),variant=arm,sources=own))

def job(arg):
    s,a,i=arg
    home=native.home(s,a,i)
    if (home/'complete.json').exists():return
    if s in SPLITS and a!=BASE:
        lock=native.read(HERE/'freeze.json')
        assert native.sha(native.arm_path(a))==lock['arms'][a]
    folder=home/'1';folder.mkdir(parents=True,exist_ok=True)
    if (folder/'trace.jsonl.gz').exists():
        folder=home/'2'
        while folder.exists():folder=home/str(int(folder.name)+1)
        folder.mkdir()
    with (folder/'runtime.log').open('w') as f, redirect_stdout(f),redirect_stderr(f):
        try:native.one(s,a,i,folder)
        except BaseException:
            traceback.print_exc(file=f)
            raise
    native.write(home/'complete.json',dict(result=native.sha(folder/'result.json'),attempt=int(folder.name)))

def run(arms,splits,low,high):
    jobs=[(s,a,i) for i in range(low,high+1) for s in splits for a in arms]
    with ProcessPoolExecutor(max_workers=min(6,len(jobs))) as pool:
        for _ in pool.map(job,jobs):pass
    print('complete',len(jobs),flush=True)

if __name__=='__main__':
    mode,*args=sys.argv[1:]
    if mode=='init':initialize()
    elif mode=='baseline':run([BASE],list(SPLITS),1,8)
    elif mode=='smoke':run([BASE],['A'],1,1)
    elif mode=='dev':
        for a in args:register(a)
        run(args,['learn'],1,24)
    elif mode=='freeze':
        for a in ('initiative','dispatch','combined'):register(a)
        native.write(HERE/'freeze.json',dict(arms={a:native.sha(native.arm_path(a)) for a in (BASE,'initiative','dispatch','combined')},formal={s:native.sha(native.manifest(s)) for s in SPLITS},at=native.utc()))
    elif mode=='test':run(['initiative','dispatch','combined'],list(SPLITS),1,8)
