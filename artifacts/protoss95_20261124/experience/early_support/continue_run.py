"""Run after the earlier validation has released its six SC2 workers."""
from pathlib import Path
import subprocess
import sys
import time

HERE=Path(__file__).resolve().parent
PRIOR=HERE.parent/'conditional'
def native_count(home,names):
    return sum(len(list((home/'games'/name).glob('*/*/complete.json'))) for name in names)
def main():
    from experiment import VALS,n
    while native_count(PRIOR,VALS)<360:
        time.sleep(12)
    protocol=n.read(HERE/'protocol.json')
    for stage in ['smoke','train','fit','validation','audit']:
        print('begin',stage,flush=True)
        call=subprocess.run([sys.executable,str(HERE/'experiment.py'),stage],start_new_session=True)
        complete=False
        if stage=='train':
            complete=native_count(HERE,('dev','learn','fresh','check'))==protocol['physical']+protocol['controls']
        if stage=='validation':
            complete=native_count(HERE,VALS)==360
        if call.returncode and not (complete and call.returncode in (-15,143)):
            raise RuntimeError(f'{stage} exited {call.returncode}')
    print('audited',flush=True)
if __name__=='__main__':
    main()
