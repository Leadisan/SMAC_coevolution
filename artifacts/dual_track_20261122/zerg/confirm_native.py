"""Locked 24-opening 2x2 screening and 300-opening paired confirmation. Fresh game per policy and seed."""
import sys
sys.dont_write_bytecode=True
from run_dual import HERE,native,sha,group,ProcessPoolExecutor
from bridge.scenarios import digest
from concurrent.futures import as_completed
from pathlib import Path
import json
def prepare_validation():
    cfg=native.load_config(5,'zerg')
    cfg['unit_balance']='native'
    matrix=native.generate_manifest(cfg,100,283100000)
    for base in (283101000,283102000):
        matrix['episodes'].extend(native.generate_manifest(cfg,100,base)['episodes'])
    for i,e in enumerate(matrix['episodes']):e['index']=i
    matrix['sha256']=digest({k:v for k,v in matrix.items() if k!='sha256'})
    native.validate_manifest(matrix)
    dest=HERE/'confirmation.json'
    if dest.exists():assert native.read(dest)==matrix
    else:native.put(dest,matrix)
    training=set(native.read(HERE/'training.json')['source_files'])
    sets=[set(e[k] for e in native.read(HERE/f'{s}.json')['episodes']) for k in ('sc2_seed','sha256') for s in ['develop','test','confirmation']]
    for start in [0,3]:
        assert not any(sets[i]&sets[j] for i in range(start,start+3) for j in range(i+1,start+3))
    assert training
def execute():
    freeze=native.read(HERE/'freeze.json')
    for path,expected in freeze['hashes'].items():
        assert sha(HERE/path)==expected,path
    for split,arms in [('test',freeze['arms']),('confirmation',freeze['confirm_arms'])]:
        n=len(native.read(HERE/f'{split}.json')['episodes'])
        jobs=[(split,a,i) for i in range(n) for a in arms if not (native.gpath(split,a,i)/'result.json').exists()]
        chunks=[jobs[k:k+12] for k in range(0,len(jobs),12)]
        with ProcessPoolExecutor(8) as pool:
            total=0
            for f in as_completed([pool.submit(group,j) for j in chunks]):
                total+=f.result();print(split,'new games',total,'/',len(jobs),flush=True)
        from audit_dual import audit
        audit(split,arms)
if __name__=='__main__':
    if sys.argv[1]=='prepare':prepare_validation()
    elif sys.argv[1]=='run':execute()
    else:raise ValueError(sys.argv[1])
