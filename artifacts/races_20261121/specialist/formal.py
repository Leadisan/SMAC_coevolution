"""Run registered 300-pair releases; other options remain technical development artifacts."""
import os,sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
HERE=Path(__file__).resolve().parent
os.environ.update(OPENBLAS_NUM_THREADS='1',OMP_NUM_THREADS='1',MKL_NUM_THREADS='1',
                  SC2PATH=str(HERE.parents[2]/'StarCraftII'),TMPDIR=str(HERE/'tmp'))
from experiment import native,MAIN
import fcntl,time

def freeze(split,arm):
    path=MAIN/'manifests'/f'{split}.json';dst=native.manifest(split)
    if not dst.exists():dst.symlink_to(path)
    native.write(HERE/f'primary_{split}.json',dict(arm=arm,manifest_sha=native.sha(dst),
        arm_sha=native.sha(native.arm_path(arm)),frozen=native.utc(),
        n=len(native.read(dst)['episodes']),primary='Native whole-game wins over all 300 openings; draws count in denominator. >85% requires at least 256 wins. Wilson interval and paired baseline deltas.'))
def process(job):
    s,a,i=job;h=native.home(s,a,i)
    if (h/'completion.json').is_file():return
    slots=[(HERE/'tmp'/f'slot_{j}.lock').open('a+') for j in range(8)]
    try:
        while True:
            got=False
            for slot in slots:
                try:fcntl.flock(slot,fcntl.LOCK_EX|fcntl.LOCK_NB);got=True;break
                except BlockingIOError:pass
            if got:break
            time.sleep(.35)
        for _ in range(4):
            att=1
            while (h/str(att)).exists():att+=1
            d=h/str(att);d.mkdir(parents=True);started=native.utc()
            try:native.one(s,a,i,d)
            except Exception as exc:
                native.write(d/'exit.json',dict(code=1,started=started,finished=native.utc(),error=str(exc)))
                if any(x in str(exc).lower() for x in ['socket','port','connection','timed out','already exited']):continue
                raise
            native.write(d/'exit.json',dict(code=0,started=started,finished=native.utc()))
            native.write(h/'completion.json',dict(attempt=att,sha=native.sha(d/'result.json')));return
        raise RuntimeError((s,a,i))
    finally:
        for f in slots:f.close()
if __name__=='__main__':
    op,s,a=sys.argv[1:4]
    if op=='freeze':freeze(s,a)
    else:
        cfg=native.read(HERE/f'primary_{s}.json')
        assert cfg['arm']==a and cfg['arm_sha']==native.sha(native.arm_path(a)) and cfg['manifest_sha']==native.sha(native.manifest(s))
        with ProcessPoolExecutor(8) as pool:list(pool.map(process,[(s,a,i) for i in range(1,cfg['n']+1)]))
