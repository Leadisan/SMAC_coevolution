"""Add two frozen ablations on the exact 300 prior confirmation seeds. Fresh CreateGame and policy per trial."""
import datetime,os,sys,gzip
from contextlib import contextmanager
from concurrent.futures import ProcessPoolExecutor,as_completed
from experiment import HERE,native,write,digest,run_job
from confirmation import prepare_confirmation,STAGES
from pysc2.run_configs.platforms import Linux

ARMS=('relay_guard','target_tree')
PROBE=[('Dev','relay_guard',2),('Test1','target_tree',2),('Dev','relay_guard',10),
       ('Test3','target_tree',5),('Dev','relay_guard',21),('Test2','target_tree',8)]

@contextmanager
def reusable_engine():
    raw=Linux.start;close=native.ReplayableEnv.close;proc=None
    def start(obj,*args,**kwargs):
        nonlocal proc
        if proc is None:proc=raw(obj,*args,**kwargs)
        return proc
    def detach(wrapper):
        wrapper.env._sc2_proc=None
    Linux.start=start;native.ReplayableEnv.close=detach
    try:yield
    finally:
        Linux.start=raw;native.ReplayableEnv.close=close
        if proc is not None:proc.close()

def parity():
    old=native.HERE;scratch=HERE/'warm_probe'
    for directory in ['panels','locks','tmp']:(scratch/directory).mkdir(parents=True,exist_ok=True)
    for split,name,i in PROBE:
        (scratch/'panels'/(split+'.json')).write_bytes((HERE/'panels'/(split+'.json')).read_bytes())
        (scratch/'locks'/(name+'.json')).write_bytes((HERE/'locks'/(name+'.json')).read_bytes())
    native.HERE=scratch
    try:
        with reusable_engine():
            for job in PROBE:native.run(job)
    finally:native.HERE=old
    rows=[]
    for split,name,i in PROBE:
        path=os.path.join('games',split,name,f'{i:03}')
        hot=native.read(scratch/path/'result.json');cold=native.read(HERE/path/'result.json')
        with gzip.open(scratch/path/'trace.json.gz','rt') as f1,gzip.open(HERE/path/'trace.json.gz','rt') as f2:
            same=f1.read()==f2.read()
        fields=['outcome','initial','scenario','steps','info','errors','version']
        rows.append(dict(split=split,arm=name,seed=hot['seed'],all_fields_identical=all(hot[k]==cold[k] for k in fields),
                    every_trace_field_identical=same,warm_replay=digest(scratch/path/'episode.SC2Replay'),cold_replay=digest(HERE/path/'episode.SC2Replay')))
    passed=all(r['all_fields_identical'] and r['every_trace_field_identical'] for r in rows)
    write(HERE/'warm_parity.json',dict(passed=passed,rows=rows))
    print('warm parity',passed,len(rows),flush=True)
    return passed

def register():
    first=prepare_confirmation()
    reg=HERE/'attribution_freeze.json'
    if reg.exists():
        existing=native.read(reg);assert existing['runner']==digest(HERE/'attribution.py');return
    assert not any(list((HERE/'games'/s/a).glob('*/result.json')) for s in STAGES for a in ARMS)
    write(reg,dict(time=datetime.datetime.now(datetime.timezone.utc).isoformat(),runner=digest(HERE/'attribution.py'),
          main_freeze=digest(HERE/'confirmation_freeze.json'),primary_arms=first['arms'],supplementary_arms=list(ARMS),
          manifests=first['manifests'],execution='seeded fresh CreateGame in reused game process only after serialized whole trace parity; fall back to cold launch',
          analysis='paired wins at fixed new/old other arm and episode-level difference in differences. Secondary factorial analysis requested after the 24-opening trial.'))

def chunk_work(chunk,use_warm):
    if use_warm:
        with reusable_engine():
            for job in chunk:run_job(job)
    else:
        for job in chunk:run_job(job)
    return len(chunk)
if __name__=='__main__':
    register()
    if sys.argv[-1]=='register':sys.exit()
    if sys.argv[-1]=='parity':parity();sys.exit()
    assert len(list((HERE/'games').glob('Confirm*/*/*/result.json')))>=600
    warm=native.read(HERE/'warm_parity.json')['passed']
    work=[(s,a,i) for s in STAGES for i in range(1,101) for a in ARMS if not (HERE/'games'/s/a/f'{i:03}'/'result.json').exists()]
    with ProcessPoolExecutor(8) as pool:
        tasks=[pool.submit(chunk_work,work[i:i+8],warm) for i in range(0,len(work),8)]
        n=0
        for future in as_completed(tasks):
            n+=future.result();print('completed',n,flush=True)
