"""Zerg second-cycle games. No access to previous 300-opening outcomes."""
import sys
sys.dont_write_bytecode=True
from pathlib import Path
HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(HERE.parent))
from run_dual import native,stock,factory,sha,reuse_engine,ProcessPoolExecutor
from bridge.scenarios import digest
from concurrent.futures import as_completed
from datetime import datetime
from handoff import Handoff
import os,tempfile
def prep():
    native.HERE=HERE
    tmp=HERE/'tmp';tmp.mkdir(exist_ok=True)
    os.environ['TMPDIR']=str(tmp);tempfile.tempdir=str(tmp)
    def make(name):
        if name in ('current','handoff'):return Handoff(name=='handoff')
        return factory(name)
    stock.make_policy=make
    old=native.read(HERE.parent/'develop.json');p=HERE/'dev.json'
    if not p.exists():native.put(p,old)
    else:assert old==native.read(p)
    cfg=old['env_args']
    matrix=native.generate_manifest(cfg,12,284100000)
    for k in (1,2):
        matrix['episodes'].extend(native.generate_manifest(cfg,12,284100000+1000*k)['episodes'])
    for i,e in enumerate(matrix['episodes']):e['index']=i
    matrix['sha256']=digest({k:v for k,v in matrix.items() if k!='sha256'})
    native.validate_manifest(matrix)
    dest=HERE/'fresh.json'
    if dest.exists():assert native.read(dest)==matrix
    else:native.put(dest,matrix)
    for key in ('sc2_seed','sha256'):
        assert len({x[key] for x in matrix['episodes']})==36
        assert {x[key] for x in old['episodes']}.isdisjoint(x[key] for x in matrix['episodes'])
def worker(jobs):
    with reuse_engine():
        for job in jobs:native.native(job)
    return len(jobs)
def run(split):
    prep()
    if split=='fresh':
        lock=native.read(HERE/'freeze.json')
        for path,h in lock['hashes'].items():assert sha(HERE/path)==h
    n=len(native.read(HERE/(split+'.json'))['episodes'])
    jobs=[(split,arm,i) for i in range(n) for arm in ['current','handoff'] if not (native.gpath(split,arm,i)/'result.json').exists()]
    chunks=[jobs[k:k+6] for k in range(0,len(jobs),6)]
    with ProcessPoolExecutor(6) as pool:
        for f in as_completed([pool.submit(worker,c) for c in chunks]):print(split,'completed',f.result(),flush=True)
def freeze():
    prep()
    assert not (HERE/'freeze.json').exists() and not list((HERE/'games/fresh').glob('*/*/result.json'))
    dev=native.read(HERE/'audit_dev.json');assert len(dev['cases'])==24
    original=native.read(HERE.parent/'freeze.json')
    files=[Path('..')/p for p in original['hashes']]+[Path(p) for p in ['batch.py','handoff.py','dev.json','fresh.json','audit_dev.json']]
    for p,h in original['hashes'].items():assert sha(HERE.parent/p)==h
    native.put(HERE/'freeze.json',dict(at=datetime.now().astimezone().isoformat(),control='frozen refined_both; action-equivalent shadow',candidate='only if partner has reached native range and original target is legal; retain one ready actor native focus order for one beat after joint entry changed actual orders, only against a conflicting tree command.',seeds=[284100000,284101000,284102000],counts=[12,12,12],thresholds_fitted=0,training_sources=['../games/develop/{forecast,refined,guardtree,refined_both}','../games/develop/both','games/dev/{current,handoff}'],hashes={str(p):sha(HERE/p) for p in files}))
if __name__=='__main__':
    if sys.argv[1]=='freeze':freeze()
    else:run(sys.argv[1])
