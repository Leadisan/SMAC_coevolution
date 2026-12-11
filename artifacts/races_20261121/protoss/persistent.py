"""Amortize Python imports across SC2 sessions. Preserve native replay receipts."""
import os
from pathlib import Path
HERE=Path(__file__).resolve().parent
for k in ('OMP_NUM_THREADS','MKL_NUM_THREADS','OPENBLAS_NUM_THREADS'):os.environ[k]='1'
os.environ['SC2PATH']=str(HERE.parents[2]/'StarCraftII')
os.environ['TMPDIR']=str(HERE/'tmp')
from concurrent.futures import ProcessPoolExecutor
import sys,gzip,json
from experiment import native,limited_one
def job(args):
    split,arm,i=args; home=native.home(split,arm,i)
    if (home/'completion.json').is_file():return
    for _ in range(5):
        attempt=1
        while (home/str(attempt)).exists():attempt+=1
        folder=home/str(attempt);folder.mkdir(parents=True)
        start=native.utc()
        try:
            limited_one(split,arm,i,folder)
        except Exception as exc:
            native.write(folder/'exit.json',dict(code=1,started=start,finished=native.utc(),error=repr(exc)))
            if any(s in str(exc).lower() for s in ('timed out','connection','port','socket','sc2 instance already exited')): continue
            raise
        native.write(folder/'exit.json',dict(code=0,started=start,finished=native.utc()))
        native.write(home/'completion.json',dict(attempt=attempt,sha=native.sha(folder/'result.json')))
        return
    raise RuntimeError(('failed attempts',args))
def smoke():
    for i in [1,2,3]:
        out=HERE/'persistent_check'/str(i);out.mkdir(parents=True,exist_ok=True)
        limited_one('D','four_unit',i,out)
        orig=native.home('D','four_unit',i);ref=orig/str(native.read(orig/'completion.json')['attempt'])
        a=native.read(out/'result.json')['episode'];b=native.read(ref/'result.json')['episode']
        assert all(a[k]==b[k] for k in ('sc2_seed','scenario_sha256','initial_state_sha256','steps','outcome'))
        with gzip.open(ref/'trace.jsonl.gz') as f,gzip.open(out/'trace.jsonl.gz') as g:assert f.read()==g.read()
    native.write(HERE/'persistent_check.json',{'scenes':[1,2,3],'all_complete_native_traces_identical':True})
if __name__=='__main__':
    op,*rest=sys.argv[1:]
    if op=='smoke':smoke()
    elif op=='batch':
        assert native.read(HERE/'persistent_check.json')['all_complete_native_traces_identical']
        split,arms,start,end,w=rest
        for a in arms.split(','):
            native.verify(native.read(native.arm_path(a))['sources'])
            if split.startswith('H') and a!='four_unit':assert native.read(HERE/f'selection_{split}.json')['arm']==a
        jobs=[(split,a,i) for i in range(int(start),int(end)+1) for a in arms.split(',')]
        with ProcessPoolExecutor(int(w)) as pool:
            for _ in pool.map(job,jobs):pass
        print(len(jobs),'verified',flush=True)
