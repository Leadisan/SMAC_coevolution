"""Native SC2 paired experiment. Per-scene receipts and a maximum of 12 real instances."""
from pathlib import Path
import os,sys,time,fcntl,gzip,json,math,hashlib
from concurrent.futures import ProcessPoolExecutor
HERE=Path(__file__).resolve().parent;ROOT=HERE.parents[2];OLD=ROOT/'artifacts/races_20261121/protoss';SPEC=OLD.parent/'specialist'
for k in ('OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS'):os.environ[k]='1'
os.environ['TMPDIR']=str(HERE/'tmp');os.environ['SC2PATH']=str(ROOT/'StarCraftII');os.environ['PYTHONDONTWRITEBYTECODE']='1'
sys.path.insert(0,str(ROOT/'artifacts/team_tactics_20261119/eval'))
import native
native.HERE=HERE
BASE='giant_cover_switch';NONGIANT='expanded_switch';FORMAL={'A':271300000,'B':271301000,'C':271302000}

def register(arm,source,additional=(),parents=(BASE,)):
    files={}
    for name in parents:files.update(native.read(native.arm_path(name))['sources'])
    for p in (source,*additional):files.update(native.frozen(p))
    native.write(native.arm_path(arm),dict(module=str(source.relative_to(ROOT)),variant=arm,sources=files))

def prepare():
    from bridge.scenarios import generate_manifest,validate_manifest
    for k in ('tmp','manifests','games','arms','reports','tmp/slots','tmp/jobs'): (HERE/k).mkdir(parents=True,exist_ok=True)
    for a in [BASE,NONGIANT]:native.write(native.arm_path(a),native.read(OLD/f'arms/{a}.json'))
    env=native.read(OLD/'manifests/D.json')['env_args']
    config={**{s:(100,k) for s,k in FORMAL.items()},'dev':(96,271200000),'verify':(96,271201000)}
    seen=set();hashes=set()
    for s,(n,k) in config.items():
        m=generate_manifest(env,n,k);validate_manifest(m);ids={x['sc2_seed'] for x in m['episodes']};hs={x['sha256'] for x in m['episodes']};assert not seen&ids and not hashes&hs;seen.update(ids);hashes.update(hs);native.write(native.manifest(s),m)
    native.write(HERE/'protocol.json',dict(incumbent=BASE,formal=FORMAL,dev={s:k for s,(n,k) in config.items() if s not in FORMAL},rosters='natural seeded Protoss 5v5 mirror, no rejection sampling in official tests',primary='whole native wins/all games, counting draws, strict >90% pooled requires at least 271/300; give all three strata, paired delta, uncertainty',training='earlier D/V/X/Y and new dev; verify for cutoff confirmation. No formal H*/test* prior games or outcomes used for fitting.',train_seeds=[31,53,79],cap=12))

def job(arg):
    s,a,i=arg
    if (s in FORMAL or s.startswith('hold')) and a!=BASE:
        lock=native.read(HERE/f'freeze_{s}.json');assert lock['arm']==a and lock['arm_sha']==native.sha(native.arm_path(a))
    home=native.home(s,a,i);jobfile=HERE/'tmp/jobs'/f'{s}_{a}_{i}'
    with jobfile.open('a') as jf:
        fcntl.flock(jf,fcntl.LOCK_EX)
        if (home/'completion.json').exists():return
        with (HERE/'tmp'/'admission').open('a') as gate:
            fcntl.flock(gate,fcntl.LOCK_EX)
            slot=None
            while slot is None:
                for j in range(12):
                    f=(HERE/'tmp'/'slots'/str(j)).open('a')
                    try:fcntl.flock(f,fcntl.LOCK_EX|fcntl.LOCK_NB)
                    except BlockingIOError:f.close();continue
                    slot=f;break
                if slot is None:time.sleep(.04)
        with slot:
            for _ in range(4):
                attempt=1
                while (home/str(attempt)).exists():attempt+=1
                folder=home/str(attempt);folder.mkdir(parents=True);t=native.utc()
                try:native.one(s,a,i,folder)
                except Exception as exc:
                    native.write(folder/'exit.json',dict(code=1,started=t,finished=native.utc(),error=repr(exc)))
                    if any(q in str(exc).lower() for q in ['socket','timed out','connection','port','sc2 instance already exited']):continue
                    raise
                native.write(folder/'exit.json',dict(code=0,started=t,finished=native.utc()));native.write(home/'completion.json',dict(attempt=attempt,sha=native.sha(folder/'result.json')));return
            raise RuntimeError(arg)

def run(jobs,w):
    with ProcessPoolExecutor(w) as p:
        for _ in p.map(job,jobs):pass
    print('complete',len(jobs),flush=True)

def fetch(s,a,i,full=False,root=HERE):
    d=root/'games'/s/a/f'{i:03d}';p=d/'completion.json'
    if not p.exists():return
    rc=native.read(p);f=d/str(rc['attempt']);r=native.read(f/'result.json');e=r['episode'];assert e['complete'] and e['balance_audit']['passed']
    if full:
        assert native.sha(f/'result.json')==rc['sha'] and native.sha(f/'trace.jsonl.gz')==r['trace_sha'] and native.sha(f/'episode.SC2Replay')==e['replay_sha256'] and native.read(f/'exit.json')['code']==0
        return e,[json.loads(z) for z in gzip.open(f/'trace.jsonl.gz','rt')]
    return e

if __name__=='__main__':
    sys.path.insert(0,str(native.ADAPTER));op,*args=sys.argv[1:]
    if op=='prepare':prepare()
    elif op=='batch':
        ss,aa,w=args;todo=[]
        for s in ss.split(','):
            m=native.read(native.manifest(s));todo.extend((s,a,i) for i in range(1,len(m['episodes'])+1) for a in aa.split(','))
        run(todo,int(w))
