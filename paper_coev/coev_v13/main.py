"""One-way study boundary: no development jobs after the independent plans are fixed."""
import concurrent.futures as cf
import subprocess
import time
from .common import DIR,ROOT,STARTS,digest,sha,read,exact,require
from .jobs import submit,log
from .study import seed_run
from .seal import seal

def locked():
    subprocess.run(['sha256sum','--check','--quiet',str(DIR/'base.sha256'),str(DIR/'study.sha256')],cwd=ROOT,check=True)
    pre=DIR/'preflight'
    require(read(pre/'trial2_1/passed.json')['parity']==48 and read(pre/'trial2_1/passed.json')['warm_parity']==48 and read(pre/'trial2_0/trained.json')['steps']['parallel']>0,'SC2')
    require(read(pre/'relations/model/accepted.json')['effort']=='high','model')

def main():
    locked()
    if not (DIR/'test_lock.json').exists():
        with cf.ThreadPoolExecutor(len(STARTS)) as pool:
            futures={pool.submit(seed_run,s):s for s in STARTS}
            for f in cf.as_completed(futures):
                try:f.result()
                except Exception as error:
                    log('seed_failure',seed=futures[f],reason=str(error))
                    raise
                log('seed_ready',seed=futures[f])
        locked()
        lock=seal()
    else:
        lock=read(DIR/'test_lock.json')
    require(lock['code_sha']==sha(DIR/'study.sha256') and lock['dev_sha']==sha(DIR/'dev_audit.json'),'modified after seal')
    log('sealed',n=len(lock['jobs']),sha=sha(DIR/'test_lock.json'))
    jobs=[submit(j) for j in lock['jobs']]
    for f in cf.as_completed(jobs):f.result()
    locked()
    exact(DIR/'tests_complete.json',dict(n=len(jobs),sha=sha(DIR/'test_lock.json')))
    log('tested',n=len(jobs))

if __name__=='__main__':main()
