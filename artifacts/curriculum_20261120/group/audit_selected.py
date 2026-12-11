"""Holdout replay audits for decisions that actually changed committed action."""
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from native_groups import HERE,read
from replay_audit import chunk
import sys

def run(phase,workers,sizes):
    files=[]
    for k in sizes:
        for alt in (HERE/'games'/phase/str(k)).glob('*/*/result.json'):
            if alt.parent.name=='base':continue
            record=read(alt)
            if not any(e['original']!=e['orders'] for e in record['trace']):continue
            base_phase='dev' if phase=='relay2dev' else phase
            base=HERE/'games'/base_phase/str(k)/alt.parents[1].name/'base/result.json'
            if not base.exists():continue
            files.extend(f for f in [alt,base] if not (f.parent/'replay_metrics.json').exists())
    with ProcessPoolExecutor(max_workers=workers) as pool:
        for _ in pool.map(chunk,[files[i:i+8] for i in range(0,len(files),8)]):pass
    print('verified',len(files),'native replay paths',flush=True)
if __name__=='__main__':
    run(sys.argv[1],int(sys.argv[2]),list(map(int,sys.argv[3].split(','))))
