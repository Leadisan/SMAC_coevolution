"""Evaluate the frozen one-beat adjustment from each independent native opening."""
from pathlib import Path
from concurrent.futures import ProcessPoolExecutor
import os
import sys
import json
import shutil
import hashlib

HERE=Path(__file__).resolve().parent
FRESH=HERE.parent
ROOT=HERE.parents[3]
sys.dont_write_bytecode=True
sys.path.insert(0,str(FRESH))
import collect
sys.path.insert(0,str(HERE))
native=collect.native
collect.HERE=HERE
native.HERE=HERE
os.environ['TMPDIR']=str(HERE/'tmp')
ARM='early_peel'

def prepare():
    lock_digest='b79898d77c4451758c314cd6cf55b354d33ee3b773b65fcc9a93d5dfa21035cf'
    assert native.sha(HERE/'protocol.md')==lock_digest
    for p in ('tmp','panels','locks'):
        (HERE/p).mkdir(exist_ok=True)
    for s in collect.STAGES:
        source=FRESH/'panels'/f'{s}.json'
        dest=HERE/'panels'/source.name
        if dest.exists():
            assert native.sha(source)==native.sha(dest)
        else:shutil.copyfile(source,dest)
    files=native.read(FRESH/'locks/join_line.json')
    files.update({str(p.relative_to(ROOT)):native.sha(p) for p in (HERE/'early_peel.py',HERE/'run_trial.py',HERE/'protocol.md',FRESH/'collect.py')})
    assert all(native.sha(ROOT/k)==v for k,v in files.items())
    path=HERE/'locks'/f'{ARM}.json'
    if not path.exists():native.write(path,files)
    assert native.read(path)==files
    return [(stage,ARM,i) for i in range(151,201) for stage in collect.STAGES]

if __name__=='__main__':
    tasks=prepare()
    if sys.argv[1]=='run':
        pending=[t for t in tasks if not (HERE/'games'/t[0]/t[1]/f'{t[2]:03}'/'observed_after.json.gz').is_file()]
        with ProcessPoolExecutor(8) as pool:
            for n in pool.map(collect.batch,[pending[i:i+5] for i in range(0,len(pending),5)]):
                pass
        print('150 games complete',flush=True)
