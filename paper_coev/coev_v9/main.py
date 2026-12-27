"""Resume-safe director. Once test_lock exists the process cannot enter development again."""
import concurrent.futures as cf
import subprocess
import time
from pathlib import Path
from .stage1 import DIR, ROOT, read, require, sha, digest, save_json
from .replicas import STARTS, run_dir
from .study import initial_tasks, prepare, run_arm, plan_only
from .dispatch import submit, exact, event
from .seal import lock

def locked():
    for fn in ('stage1.sha256','replicas.sha256','study.sha256'):
        subprocess.run(['sha256sum','--check','--quiet',str(DIR/fn)],cwd=ROOT,check=True)
    require(not any(read(DIR/'preflight/waves/corrected_parity.json')['diffs'].values()),'evaluator parity')
    sim=read(DIR/'preflight/real/check.json')
    require(not sim['gate']['changed'] and not sim['gate']['admitted'] and sim['units6']==8,'clone parity')
    require(read(DIR/'preflight/paired_training/check.json')['starts_matched'],'training starts')
    require(read(DIR/'preflight/v9_runtime/accepted.json')['model_requested']=='gpt-6.3-astra','model preflight')

def seed_run(seed):
    base,active,initial=prepare(seed)
    locked()
    result={'base':dict(model=base,program=initial['current_program'])}
    with cf.ThreadPoolExecutor(4) as pool:
        plan=pool.submit(plan_only,seed,base,active,initial)
        dec=pool.submit(run_arm,seed,'decoupled',base,active,initial)
        tasks=initial_tasks(seed,active,initial)
        full=pool.submit(run_arm,seed,'full',base,active,initial,tasks)
        upfront=pool.submit(run_arm,seed,'precommit',base,active,initial,tasks)
        for f in cf.as_completed([plan,dec,full,upfront]):
            item=f.result()
            if f==plan:
                result['planning']=item
            else:
                result.update(item)
    while not (run_dir(seed)/'stage1.exit').exists():
        time.sleep(10)
    require(int((run_dir(seed)/'stage1.exit').read_text())==0,'stage1 failed')
    exact(run_dir(seed)/'plans.json',result)
    return result

def run():
    locked()
    if not (DIR/'test_lock.json').exists():
        with cf.ThreadPoolExecutor(3) as pool:
            fs={pool.submit(seed_run,s):str(s) for s in STARTS}
            plans={fs[f]:f.result() for f in cf.as_completed(fs)}
        locked()
        frozen=lock(plans)
    else:
        frozen=read(DIR/'test_lock.json')
        require(frozen['audit_digest']==digest(read(DIR/'dev_audit.json')) and
                frozen['code_lock_sha']==sha(DIR/'study.sha256'),'protocol changed after seal')
    event('sealed',jobs=len(frozen['jobs']),lock=sha(DIR/'test_lock.json'))
    futures=[submit(job) for job in frozen['jobs']]
    for f in cf.as_completed(futures):
        f.result()
    locked()
    exact(DIR/'tests_complete.json',dict(jobs=len(futures),test_lock_sha=sha(DIR/'test_lock.json')))
    event('all_test_jobs_complete',n=len(futures))

if __name__=='__main__':
    run()
