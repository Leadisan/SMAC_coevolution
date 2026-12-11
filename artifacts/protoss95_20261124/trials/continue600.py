"""Resume partial training and locked screening, then train on the complete development matrix."""
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import subprocess, sys
HERE=Path(__file__).resolve().parent
PYTHON=sys.executable
def call(name,cmd):
    with (HERE/(name+'.log')).open('a') as log:
        print('START',*cmd,file=log,flush=True)
        result=subprocess.run([PYTHON,*cmd],cwd=HERE,stdout=log,stderr=subprocess.STDOUT)
        print('EXIT',result.returncode,file=log,flush=True)
    return result.returncode
def play(name,split,arms,end,workers,lock=None):
    for w in (workers,2,1):
        args=['run.py','play',split,arms,str(w),'1',str(end)]
        if lock:args.append(lock)
        if call(name,args)==0:return
    raise RuntimeError(name)
big='trainbig1,trainbig2,trainbig3'
extra='trainextra1,trainextra2,trainextra3'
small='train1,train2,train3'
valid='validbig1,validbig2,validbig3'
newvalid='valid600a,valid600b,valid600c'
core='giant_cover_switch,forward_model,shot_history_safe,screen_orbit'
def plan():
    import run
    old=set();configs=set()
    for path in (HERE/'manifests').glob('*.json'):
        if path.stem in newvalid.split(','):continue
        for e in run.n.read(path)['episodes']:old.add(e['sc2_seed']);configs.add(e['sha256'])
    cfg=run.n.read(run.n.manifest('train1'))['env_args']
    for j,s in enumerate(newvalid.split(',')):
        m=run.generate_manifest(cfg,48,296500000+1000*j);run.validate_manifest(m)
        for e in m['episodes']:
            assert e['sc2_seed'] not in old and e['sha256'] not in configs
            old.add(e['sc2_seed']);configs.add(e['sha256'])
        run.n.write(run.n.manifest(s),m)
def develop():
    play('resume600_big',big,core,128,4)
    play('resume600_geometry',extra,'geometry_blend',48,4)
    assert call('fit600',['partial_dispatch_fit.py',small+','+extra,big,'dispatch_600'])==0
    assert call('fit600_cross',['crossfit.py',small+','+extra+','+big,'cross600'])==0
    arms='giant_cover_switch,forward_model,shot_history_safe,dispatch_600,cross600_k0,cross600_k1,geometry_blend'
    lock='fresh600_verify'
    import run
    run.n.write(HERE/'freezes'/(lock+'.json'),dict(panels={s:run.n.sha(run.n.manifest(s)) for s in newvalid.split(',')},arms={a:run.n.sha(run.n.arm_path(a)) for a in arms.split(',')},frozen=run.n.utc()))
    play('screen600',newvalid,arms,48,5,lock)
    assert call('cross600_verified',['cross_report.py','cross600',newvalid,'valid600'])==0
    for a in arms.split(',')[1:]:assert call('verified600',['compare.py',newvalid,'giant_cover_switch',a])==0
def screen():
    play('resume144_k0',valid,'forward_model',48,4,'bigscreen_k0')
    play('resume144_core',valid,'dispatch_216,cross216_k0,cross216_k1',48,5,'screen216')
    assert call('cross216_verified',['cross_report.py','cross216',valid,'validbig'])==0
    for a in ('forward_model','shot_history_safe','dispatch_216','cross216_k0','cross216_k1'):
        assert call('verified216',['compare.py',valid,'giant_cover_switch',a])==0
    play('resume144_region',valid,'guarded_model,region_guard',48,4,'bigscreen_region')
    for a in ('guarded_model','region_guard'):assert call('verified216',['compare.py',valid,'giant_cover_switch',a])==0
def timing():
    play('resume96_timing',big,'cross216_k1,retry_commit,retry_three',32,2)
    assert call('timing96_verified',['timing_report.py'])==0
def main():
    plan()
    with ThreadPoolExecutor(3) as ex:
        jobs=[ex.submit(fn) for fn in (develop,screen,timing)]
        for job in jobs:job.result()
if __name__=='__main__':main()
