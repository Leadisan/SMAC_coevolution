"""Run 128 fresh complete game pairs as a predeclared development replication."""
from concurrent.futures import ThreadPoolExecutor
import json
import os
from pathlib import Path
import subprocess
import sys
import run
from run import HERE,NATIVE,OLD,ROOT,arm_path,home,manifest,pins,read,sha,utc,verify,write

ALLOW=('split_muster','guarded_spacing','battle_team','beam_targets','fire_exchange','giant_exchange')
CONFIG=HERE/'extra_dev_protocol.json'

def prep():
    sys.path.insert(0,str(run.ADAPTER))
    from bridge.scenarios import generate_manifest,validate_manifest
    m=generate_manifest(read(HERE/'protocol.json')['env'],128,113500000);validate_manifest(m)
    timing=ROOT/'artifacts/timing_cycle_20261119'
    history=read(timing/'evaluation/history.json')
    for p in [*(timing/'data').rglob('*manifest*.json'),*(timing/'evaluation/manifests').glob('*.json'),*(OLD/'manifests').glob('*.json'),*(HERE/'manifests').glob('*.json')]:
        if p.name!='C.json' and read(p).get('episodes'):history.update(pins(p))
    seeds,configs=set(),set()
    for filename in history:
        for r in read(ROOT/filename)['episodes']:
            seeds.add(r['sc2_seed']);configs.add(r['sha256'])
    for r in m['episodes']:
        assert r['sha256'] not in configs and r['sc2_seed'] not in seeds
        seeds.add(r['sc2_seed']);configs.add(r['sha256'])
    write(manifest('C'),m)
    write(CONFIG,dict(utc=utc(),manifest=sha(manifest('C')),prior_manifests=len(history),original_protocol=sha(HERE/'protocol.json'),
          candidates=list(ALLOW),eligibility='positive combined D1+D2 gain and neither batch negative for competing finalists; fire_exchange/giant_exchange require positive net on BOTH original batches.',
          selection='Prefer consistent positive direction across D1,D2,C; then highest total gain; ties use simpler controller. This is development. A+B remains untouched and receives one selected candidate.',
          source=pins(Path(__file__).resolve(),HERE/'run.py',HERE/'report.py',OLD/'results.py')))

def guard(split,arm):
    assert split=='C' and arm in ALLOW
    policy=read(CONFIG);verify(policy['source']);assert policy['manifest']==sha(manifest('C'))
    verify(read(arm_path(arm))['sources'])
    if arm!='split_muster':
        results=read(HERE/'reports'/arm/'development.json')
        batch=[x['net'] for x in results['strata']['split'].values()]
        assert min(batch)>=0 and sum(batch)>0
        if arm in ('fire_exchange','giant_exchange'):assert min(batch)>0

def dispatch(job):
    arm,i=job;root=home('C',arm,i)
    if (root/'completion.json').exists():return
    for _ in range(5):
        ordinal=1
        while (root/str(ordinal)).exists():ordinal+=1
        folder=root/str(ordinal);folder.mkdir(parents=True);start=utc()
        with (folder/'log.txt').open('x') as f:
            proc=subprocess.run([NATIVE,__file__,'one',arm,str(i),folder],cwd=ROOT,env=dict(os.environ,SC2PATH=str(ROOT/'StarCraftII'),OPENBLAS_NUM_THREADS='1',OMP_NUM_THREADS='1',MKL_NUM_THREADS='1',PYTHONDONTWRITEBYTECODE='1'),stdout=f,stderr=subprocess.STDOUT)
        write(folder/'exit.json',dict(code=proc.returncode,started=start,finished=utc()))
        if proc.returncode==0:
            write(root/'completion.json',dict(attempt=ordinal,sha=sha(folder/'result.json')));return
        tail=(folder/'log.txt').read_text(errors='replace')[-3000:]
        if not any(t in tail.lower() for t in ('socket','port','connection','timed out','sc2 instance already exited')):raise RuntimeError(tail)
    raise RuntimeError(tail)

def batch(arms,n):
    for arm in arms.split(','):guard('C',arm)
    jobs=[(arm,i) for i in range(1,129) for arm in arms.split(',')]
    with ThreadPoolExecutor(max_workers=int(n)) as pool:
        for _ in pool.map(dispatch,jobs):pass
    print('C complete',len(jobs),arms,flush=True)

def report(arm):
    import report as analysis
    analysis.guard=guard
    return analysis.aggregate('C',arm)
if __name__=='__main__':
    op,*args=sys.argv[1:]
    if op=='one':
        arm,i,folder=args;guard('C',arm);run.native.one('C',arm,int(i),Path(folder))
    else:{'prepare':prep,'batch':batch,'report':report}[op](*args)
