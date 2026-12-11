"""Run Zerg native complete-game paired experiments in an isolated results directory."""
import sys
sys.dont_write_bytecode = True
import json, hashlib, os, tempfile
from pathlib import Path
from itertools import islice
from concurrent.futures import ProcessPoolExecutor
from contextlib import contextmanager
HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
LEGACY = ROOT/'artifacts/races_20261121/zerg'
PREVIOUS = ROOT/'artifacts/cycle_20261122/zerg'
sys.path[:0] = [str(LEGACY), str(PREVIOUS)]
import run as native
import policy as stock
from bridge.scenarios import digest
from pysc2.run_configs.platforms import Linux
native.HERE = HERE
TMP = HERE/'tmp'
TMP.mkdir(exist_ok=True)
os.environ['TMPDIR'] = str(TMP)
tempfile.tempdir = str(TMP)
original_factory = stock.make_policy
def factory(name):
    if name in ('new','tree','both','refined','guardtree','refined_both'):
        from dual_policy import DualPolicy
        return DualPolicy(name)
    return original_factory(name)
stock.make_policy = factory
def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()
def prepare():
    cfg = native.load_config(5,'zerg')
    cfg['unit_balance'] = 'native'
    for name, base, blocks, count in [('develop',281100000,1,24),('test',282100000,3,8)]:
        matrix = native.generate_manifest(cfg,count,base)
        for k in range(1, blocks):
            matrix['episodes'].extend(native.generate_manifest(cfg,count,base+1000*k)['episodes'])
        for i, record in enumerate(matrix['episodes']):
            record['index'] = i
        matrix['sha256'] = digest({k: v for k,v in matrix.items() if k!='sha256'})
        native.validate_manifest(matrix)
        dest=HERE/(name+'.json')
        if dest.exists():
            assert native.read(dest)==matrix
        else:
            native.put(dest,matrix)
@contextmanager
def reuse_engine():
    original_start,original_close = Linux.start,native.ReplayableEnv.close
    process=[]
    def start(run_config,*args,**kwargs):
        if not process:
            process.append(original_start(run_config,*args,**kwargs))
        return process[0]
    def close(env):
        env.env._sc2_proc = None
    Linux.start,native.ReplayableEnv.close = start,close
    try:
        yield
    finally:
        Linux.start,native.ReplayableEnv.close = original_start,original_close
        if process:
            process[0].close()
def group(jobs):
    with reuse_engine():
        for job in jobs:
            native.native(job)
    return len(jobs)
def run_panel(split,arms):
    prepare()
    if split=='test':
        freeze=native.read(HERE/'freeze.json')
        for p,h in freeze['hashes'].items():
            assert sha(HERE/p)==h,p
    n=len(native.read(HERE/(split+'.json'))['episodes'])
    jobs=[(split,a,i) for i in range(n) for a in arms if not (native.gpath(split,a,i)/'result.json').exists()]
    with ProcessPoolExecutor(min(6,len(jobs)) or 1) as pool:
        batches=[jobs[i:i+6] for i in range(0,len(jobs),6)]
        for count in pool.map(group,batches):
            print('completed',count,flush=True)
if __name__=='__main__':
    phase=sys.argv[1]
    if phase=='prepare':prepare()
    else:
        split='test' if phase=='test' else 'develop'
        arms={'base':['forecast'],'discover':['new'],'learn':['tree','both'],'repair':['refined','guardtree','refined_both'], 'test':['forecast','new','tree','both']}[phase]
        if phase=='test':arms=native.read(HERE/'release.json')['arms']
        run_panel(split,arms)
