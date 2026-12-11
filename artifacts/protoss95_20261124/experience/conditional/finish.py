"""Fit only after all native development jobs have closed; validate only frozen policies."""
from pathlib import Path
import subprocess
import sys
import time
HERE=Path(__file__).resolve().parent
def main():
    import run
    spec=run.n.read(HERE/'train_spec.json')
    expected=sum(len(r['branches']) for r in spec)+sum(i%13==0 for i in range(len(spec)))
    splits={r['split'] for r in spec}
    while True:
        done=sum(len(list((HERE/'games'/s).glob('*/*/complete.json'))) for s in splits)
        if done>=expected:break
        time.sleep(15)
    for cmd in [('fit.py','fit'),('run.py','validation'),('fit.py','audit'),('report.py',)]:
        subprocess.run([sys.executable,str(HERE/cmd[0]),*cmd[1:]],check=True)
if __name__=='__main__':main()
