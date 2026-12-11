"""Native SC2, explicit role-conditioned game arms, same-manifest paired comparisons."""
from pathlib import Path
import os,sys,json,gzip,hashlib
from concurrent.futures import ThreadPoolExecutor
HERE=Path(__file__).resolve().parent
ROOT=HERE.parents[2];OLD=ROOT/'artifacts/curriculum_20261120/deployment'
sys.path.insert(0,str(ROOT/'artifacts/team_tactics_20261119/eval'))
import native
native.HERE=HERE;native.__file__=__file__
os.environ['TMPDIR']=str(HERE/'tmp');os.environ['PYTHONDONTWRITEBYTECODE']='1'
def read(p):return json.loads(p.read_text())
def limited_one(split,arm,index,folder):
    from fcntl import flock,LOCK_EX,LOCK_NB
    import time
    # Each process holds one POSIX lock for its native SC2 lifetime, shared
    # across asynchronous development and baseline batches.
    slotdir=HERE/'tmp'/'slots';slotdir.mkdir(exist_ok=True)
    while True:
        for i in range(12):
            f=(slotdir/str(i)).open('a')
            try:flock(f,LOCK_EX|LOCK_NB)
            except BlockingIOError:
                f.close()
                continue
            with f:return native.one(split,arm,index,folder)
        time.sleep(.35)

def prepare():
    base=read(OLD/'arms/four_unit.json')
    native.write(native.arm_path('four_unit'),base)
    sys.path.insert(0,str(native.ADAPTER))
    from bridge.scenarios import generate_manifest,validate_manifest
    env=read(OLD/'manifests/scale.json')['env_args']
    for s,n,start in [('D',72,260300000),('V',96,260301000),('H',300,260302000),('H2',300,260303000),('T',96,260304000),('H3',300,260305000)]:
        m=generate_manifest(env,n,start);validate_manifest(m);native.write(native.manifest(s),m)
    native.write(HERE/'protocol.json',dict(incumbent='four_unit',primary='whole-game wins / all starts including draws. Greater than 85% means at least 256 of 300. Exact paired wins and Wilson 95% interval reported.',discovery='D first 32 for fast screening then the remaining 40; V independent development validation; T additional development if needed. H/H2/H3 independent full confirmation with a new frozen source and a new seed group after any revision.',legality='shared visible enemy positions and types, allied own state, legal movements and attack actions; hidden enemy orders, weapon recharge and positions offline only.',original_lock=native.sha(OLD/'arms/four_unit.json')))
def register(arm,code,extras=()):
    src=HERE/code;base=read(native.arm_path('four_unit'))
    native.write(native.arm_path(arm),dict(module=str(src.relative_to(ROOT)),variant=arm,sources={**base['sources'],**native.frozen(src),**{str(p.relative_to(ROOT)):native.sha(p) for p in extras}}))
def batch(s,arms,i,j,n):
    for a in arms.split(','):
        native.verify(read(native.arm_path(a))['sources'])
        if s.startswith('H') and a!='four_unit':assert a==read(HERE/f'selection_{s}.json')['arm']
    jobs=[(s,a,k) for k in range(int(i),int(j)+1) for a in arms.split(',')]
    with ThreadPoolExecutor(max_workers=int(n)) as pool:
        for _ in pool.map(native.dispatch,jobs):pass
    print(len(jobs),'verified jobs',flush=True)
if __name__=='__main__':
    op,*a=sys.argv[1:]
    if op=='one':limited_one(a[0],a[1],int(a[2]),Path(a[3]))
    elif op=='prepare':prepare()
    elif op=='register':register(a[0],a[1],[HERE/v for v in a[2:]])
    elif op=='batch':batch(*a)
