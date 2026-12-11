"""Recreate original seeded SC2 games and make a pre-specified one-beat intervention."""
from concurrent.futures import ProcessPoolExecutor
from contextlib import redirect_stdout, redirect_stderr, contextmanager
import sys,os,traceback
from pathlib import Path
sys.dont_write_bytecode = True
from diagnostic_cases import HERE, ROOT, ARCH, read
sys.path.insert(0,str(ROOT/'artifacts/team_tactics_20261119/eval'))
import native
native.HERE = HERE
native.manifest = lambda s: ARCH/'manifests'/(s+'.json')
sys.path.insert(0,str(native.ADAPTER))
os.environ.update(SC2PATH=str(ROOT/'StarCraftII'),PYTHONDONTWRITEBYTECODE='1',TMPDIR=str(HERE/'tmp'),
                  OMP_NUM_THREADS='1',OPENBLAS_NUM_THREADS='1',MKL_NUM_THREADS='1')
from bridge.environment import ReplayableEnv
from pysc2.run_configs.platforms import Linux

@contextmanager
def reuse():
    launch, close, process = Linux.start, ReplayableEnv.close, []
    def start(obj,*args,**kwargs):
        if not process:
            process.append(launch(obj,*args,**kwargs))
        return process[0]
    def leave(obj):
        obj.env._sc2_proc = None
    Linux.start, ReplayableEnv.close = start, leave
    try:
        yield
    finally:
        Linux.start, ReplayableEnv.close = launch, close
        if process:
            process[0].close()

def arm(j):
    return 'giant_cover_switch' if j['mode']=='control' else j['mode']+'_'+str(j['seed'])

def jobs():
    (HERE/'tmp').mkdir(exist_ok=True)
    cases=read(HERE/'interventions.json')['cases']
    for j in cases:
        label=arm(j)
        if j['mode']=='control':
            desc=read(ARCH/'arms'/'giant_cover_switch.json')
        else:
            key='combined' if j['mode']=='omit' else 'giant_cover_switch'
            desc=read(ARCH/'arms'/(key+'.json'))
            desc['module']=str((HERE/'pulse.py').relative_to(ROOT));desc['variant']=label
            for name in ('pulse.py','interventions.json'):
                desc['sources'].update(native.frozen(HERE/name))
        native.write(native.arm_path(label),desc)
    return cases

def run_chunk(chunk):
    with reuse():
        for j in chunk:
            base=HERE/'games'/str(j['seed'])/j['mode']
            if (base/'complete.json').exists():continue
            count=1
            while (base/str(count)).exists():count+=1
            folder=base/str(count);folder.mkdir(parents=True)
            with (folder/'runtime.log').open('w') as log, redirect_stdout(log),redirect_stderr(log):
                try:
                    native.one(j['split'],arm(j),j['scene'],folder)
                except BaseException:
                    traceback.print_exc(file=log)
                    raise
            native.write(base/'complete.json',dict(attempt=count,sha=native.sha(folder/'result.json')))
    return len(chunk)

if __name__=='__main__':
    cases=jobs()
    if sys.argv[1]=='smoke':
        run_chunk(cases[:1])
    else:
        chunks=[cases[i:i+6] for i in range(0,len(cases),6)]
        with ProcessPoolExecutor(min(6,len(chunks))) as pool:
            done=0
            for n in pool.map(run_chunk,chunks):
                done+=n
                print(done,'/',len(cases),flush=True)
