"""Preserve native pairing and share the existing SC2 concurrency allocation."""
from pathlib import Path
import subprocess,sys,time
from fcntl import flock,LOCK_EX,LOCK_NB
HERE=Path(__file__).resolve().parent
OLD=HERE.parent/'early_support'
NATIVE=sys.executable
def call(args,log):
    with (HERE/log).open('a') as fd:
        for attempt in range(3):
            r=subprocess.run([NATIVE,*map(str,args)],stdout=fd,stderr=fd)
            if r.returncode==0:return
            time.sleep(3)
        raise RuntimeError((args,r.returncode))
def main():
    with (HERE/'process.lock').open('w') as f:
        flock(f,LOCK_EX|LOCK_NB)
        while not (OLD/'validation_result.json').is_file():
            time.sleep(8)
        # Older experiment's workers have exited. Start two independent research lines.
        transfer=OLD/'transfer/experiment.py'
        with (OLD/'transfer/native.log').open('a') as out:
            portability=subprocess.Popen([NATIVE,str(transfer)],stdout=out,stderr=out)
            if not (HERE/'matrix.json').is_file():
                call([HERE/'campaign.py','train',3],'train.log')
                call([HERE/'campaign.py','fit'],'fit.log')
            if not (HERE/'validation_result.json').is_file():
                call([HERE/'campaign.py','validation',4 if portability.poll() is not None else 3],'validation.log')
                call([HERE/'campaign.py','audit'],'audit.log')
            if portability.wait()!=0:raise RuntimeError('portability did not finish')
if __name__=='__main__':main()
