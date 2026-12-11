import json,os
from concurrent.futures import ProcessPoolExecutor
from experiment import HERE,PREVIOUS,ROOT,write,digest,native,run_job
cases=native.read(HERE/'surgery_cases.json');arms=['binding_base','binding_actor','binding_target','binding_both']
def run_binding(job):
    os.environ['TERRAN_BIND_CASE']=json.dumps(cases[job[-1]-1])
    return run_job(job)
if __name__=='__main__':
    panel=native.read(HERE/'panels/Dev.json')
    panel['episodes']=[r['episode'] for r in cases]
    # Canonical seed/sha of each historical episode is carried through unchanged.
    panel['sha256']=native.digest(panel['episodes']);write(HERE/'panels/Binding.json',panel)
    for arm in arms:
        lock=dict(native.read(HERE/'locks/join_line.json'))
        for f in ['binding.py','binding_model.py','surgery_cases.json','find_surgery.py',arm+'.py']:
            lock[str((HERE/f).relative_to(ROOT))]=digest(HERE/f)
        path=HERE/'locks'/(arm+'.json')
        if path.exists():assert lock==native.read(path)
        else:write(path,lock)
    jobs=[('Binding',arm,i) for i in range(1,len(cases)+1) for arm in arms]
    with ProcessPoolExecutor(2) as pool:
        for r in pool.map(run_binding,jobs):print(*r,flush=True)
