from concurrent.futures import ThreadPoolExecutor
import os
from pathlib import Path
import sys
HERE=Path(__file__).resolve().parent
ROOT=HERE.parents[2]
MAIN=HERE.parent/'protoss'
sys.path.insert(0,str(ROOT/'artifacts/team_tactics_20261119/eval'))
import native
native.HERE=HERE;native.__file__=__file__
os.environ['TMPDIR']=str(HERE/'tmp')
def prepare():
    base=native.read(MAIN/'arms/four_unit.json')
    native.write(native.arm_path('four_unit'),base)
    for s in ['D','V','H','T']:
        src=MAIN/'manifests'/f'{s}.json'
        dst=native.manifest(s);dst.parent.mkdir(exist_ok=True)
        if not dst.exists():dst.symlink_to(src)
    for a in ['hunter','beam','commit','auto','combined']:register(a,'giant.py')
def register(arm,file):
    f=HERE/file;base=native.read(native.arm_path('four_unit'))
    native.write(native.arm_path(arm),dict(variant=arm,module=str(f.relative_to(ROOT)),
        sources={**base['sources'],**native.frozen(f),**native.frozen(HERE/'giant.py')}))
def batch(s,arms,first,last,workers,filter):
    eps=native.read(native.manifest(s))['episodes'];jobs=[]
    for i in range(int(first),int(last)+1):
        team=eps[i-1]['episode_config']['team_gen']['ally_team']
        if filter=='giant' and 'colossus' not in team:continue
        for a in arms.split(','):jobs.append((s,a,i))
    with ThreadPoolExecutor(int(workers)) as e:list(e.map(native.dispatch,jobs))
    print('completed',len(jobs),flush=True)
if __name__=='__main__':
    op,*a=sys.argv[1:]
    if op=='one':
        import fcntl,time
        from contextlib import ExitStack
        with ExitStack() as bag:
            slots=[bag.enter_context((HERE/'tmp'/f'slot_{j}.lock').open('a+')) for j in range(8)]
            acquired=False
            while not acquired:
                for slot in slots:
                    try:fcntl.flock(slot,fcntl.LOCK_EX|fcntl.LOCK_NB);acquired=True;break
                    except BlockingIOError:pass
                if not acquired:time.sleep(.4)
            native.one(a[0],a[1],int(a[2]),Path(a[3]))
    else:{'batch':batch,'register':register,'prepare':prepare}[op](*a)
