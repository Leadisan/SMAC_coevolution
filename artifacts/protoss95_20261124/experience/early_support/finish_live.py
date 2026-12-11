"""Watch the active native trainer, resume missing jobs and process the sealed validation."""
from pathlib import Path
import subprocess,sys,time,fcntl
HERE=Path(__file__).resolve().parent
def active(stage):
    for p in Path('/proc').glob('[0-9]*/cmdline'):
        try:args=p.read_bytes().decode(errors='replace').split('\0')
        except OSError:continue
        if len(args)>2 and args[1].endswith('/early_support/experiment.py') and args[2]==stage:return True
    return False
def call(stage):
    subprocess.run([sys.executable,str(HERE/'experiment.py'),stage],check=True)
def count(names):
    return sum(len(list((HERE/'games'/s).glob('*/*/complete.json'))) for s in names)
def main():
    with (HERE/'finish_live.lock').open('w') as f:
        fcntl.flock(f,fcntl.LOCK_EX|fcntl.LOCK_NB)
        import json
        protocol=json.loads((HERE/'protocol.json').read_text())
        for stage,names,goal in [('train',('learn','dev','fresh','check'),protocol['physical']+protocol['controls']),('validation',('valid1','valid2','valid3'),360)]:
            if stage=='validation' and not (HERE/'validation_lock.json').exists():call('fit')
            for attempt in range(3):
                while active(stage):
                    time.sleep(8)
                if count(names)==goal:break
                try:call(stage)
                except subprocess.CalledProcessError:
                    if attempt==2:raise
            assert count(names)==goal,(stage,count(names),goal)
        if not (HERE/'validation_result.json').exists():call('audit')
if __name__=='__main__':main()
