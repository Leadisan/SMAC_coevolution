from pathlib import Path
import sys,os,time,json,hashlib,fcntl
from concurrent.futures import ProcessPoolExecutor
HOME=Path(__file__).resolve().parent
ROOT=HOME.parents[2];LEGACY=ROOT/'artifacts/races_20261121/zerg'
sys.path.insert(0,str(LEGACY))
import run as env
import policy as prior
original=prior.make_policy
env.HERE=HOME
(HOME/'tmp').mkdir(exist_ok=True);os.environ['TMPDIR']=str(HOME/'tmp')
def factory(name):
    if name=='forecast':return original(name)
    if name in ('tree1','camp','hydra'):return original(name)
    from cycle_policy import make
    return make(name)
prior.make_policy=factory
def put(path,d):
    q=path.with_suffix('.tmp');q.write_text(json.dumps(d,indent=2,ensure_ascii=False));q.replace(path)
def initialize():
    cfg=env.load_config(5,'zerg');cfg['unit_balance']='native'
    for name,base,n in [('train',271000000,140),('dev',271010000,140),('refine',271020000,140),('blinddev',271030000,140),('confirm',271100000,100),('confirm2',271110000,100),('confirm3',271120000,100)]:
        if name.startswith('confirm'):
            m=env.generate_manifest(cfg,100,base)
            for off in (1000,2000):
                m['episodes']+=env.generate_manifest(cfg,100,base+off)['episodes']
            for i,x in enumerate(m['episodes']):x['index']=i
            from bridge.scenarios import digest
            m['sha256']=digest({k:v for k,v in m.items() if k!='sha256'})
        else:m=env.generate_manifest(cfg,n,base)
        env.validate_manifest(m);p=HOME/(name+'.json')
        if p.exists():assert json.loads(p.read_text())==m
        else:put(p,m)
    put(HOME/'protocol.json',dict(upper='Hypotheses trained and selected on development only. All old formal and current formal outcomes sealed until candidate frozen and all test games complete.',baseline='Frozen forecast only; check against freeze_R2 in prior run.',map='SMACv2 zerg 5v5, native balance, difficulty 7, 8 loops per decision.',primary='Complete matched trials on 3 independent 100-scene panels. Report each win fraction and pooled, pairing by opening; draw counts as non-win. More than 80% needs 81/100 per segment.',concurrency=15))
    for d in ('slots','case_locks'): (HOME/d).mkdir(exist_ok=True)
def native(job):
    s,a,i=job;d=HOME/'games'/s/a/f'{i:03d}';stamp=HOME/'case_locks'/f'{s}_{a}_{i}'
    with stamp.open('a') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX)
        if (d/'result.json').exists():return
        while True:
            for j in range(15):
                with (HOME/'slots'/str(j)).open('a') as slot:
                    try:fcntl.flock(slot,fcntl.LOCK_EX|fcntl.LOCK_NB)
                    except BlockingIOError:continue
                    return env.run(job)
            time.sleep(.25)
def batch(split,arms,start,end,poolsize):
    jobs=[(split,a,i) for i in range(int(start),int(end)) for a in arms.split(',')]
    with ProcessPoolExecutor(int(poolsize)) as ex:list(ex.map(native,jobs))
if __name__=='__main__':
    if sys.argv[1]=='prepare':initialize()
    else:batch(*sys.argv[1:])
