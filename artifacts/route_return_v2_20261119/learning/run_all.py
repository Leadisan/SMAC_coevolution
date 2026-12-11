"""Prepare the signed GLM contract and run six matched native/learner streams."""
import os
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor
import subprocess
import sys

HERE=Path(__file__).resolve().parent
NATIVE=HERE.parents[2]/'SMAC_skills/sc2_skill_adapter/.venv/bin/python'
env=dict(os.environ,OPENBLAS_NUM_THREADS='1',MKL_NUM_THREADS='1',OMP_NUM_THREADS='1',PYTHONDONTWRITEBYTECODE='1')
if not (HERE/'protocol.json').is_file():
    subprocess.run([str(NATIVE),str(HERE/'route_train.py'),'prepare'],env=env,cwd=HERE,check=True)
def run_arm(job):
    arm,seed=job
    with (HERE/f'{arm}-{seed}.log').open('x') as stream:
        subprocess.run([str(NATIVE),'-u',str(HERE/'route_train.py'),'run','--arm',arm,'--seed',str(seed)],
                       env=env,cwd=HERE,stdout=stream,stderr=subprocess.STDOUT,check=True)
with ThreadPoolExecutor(max_workers=6) as pool:
    list(pool.map(run_arm,[(a,s) for a in ['control','revised'] for s in [171,172,173]]))
print('6 native jobs completed')
