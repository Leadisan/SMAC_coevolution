"""Change only one teammate order at a time; no feedback loop into evaluated policy."""
import sys
from concurrent.futures import ProcessPoolExecutor
from census import ART, CYCLE, HERE, NIGHT, dump, frames, read
import native_probe as p
p.PROBE=HERE/'helper_probe'
p.native.HERE=p.PROBE
p.os.environ['TMPDIR']=str(p.PROBE/'tmp')

def prepare():
    for folder in ['locks','panels','tmp']:(p.PROBE/folder).mkdir(exist_ok=True,parents=True)
    rows=[]
    for opening,actor,steps,targets,name in [('003',4,[22,23,24],[8],'heal exposed u2 instead of u1'),('042',1,[15,16],list(range(6,11)),'support with a chosen direct shot instead of continuing west')]:
        base=NIGHT/'games/Confirm1/join_line'/opening
        m=read(NIGHT/'panels/Confirm1.json');scene=m['episodes'][int(opening)-1]
        tr=frames(base/'trace.json.gz')
        for step in steps:
            f=tr[step-1]
            for a in dict.fromkeys([f['actions'][actor],*targets]):
                if f['masks'][actor][a]:
                    rows.append(dict(seed=scene['sc2_seed'],actor=actor,step=step,action=a,original_actions=f['actions'],episode=scene,original=str(base.relative_to(ART)),original_result='loss',reason=name))
    p.native.write(p.PROBE/'cases.json',rows)
    m['episodes']=[r['episode'] for r in rows];p.native.write(p.PROBE/'panels/Cases.json',m)
    lock=read(CYCLE/'locks/join_line.json')
    for path in [HERE/'helper_probe.py',HERE/'native_probe.py',HERE/'action_branch.py',NIGHT/'attribution.py']:lock[str(path.relative_to(ART.parent))]=p.native.sha(path)
    p.native.write(p.PROBE/'locks/action_branch.json',lock)
    print(len(rows),'native paired actions')
if __name__=='__main__':
    if sys.argv[1]=='prepare':prepare()
    if sys.argv[1]=='run':
        ids=[i for i,_ in enumerate(read(p.PROBE/'cases.json')) if not (p.PROBE/'games/Cases/action_branch'/f'{i+1:03}'/'result.json').exists()]
        with ProcessPoolExecutor(2) as ex:
            for r in ex.map(p.batch,[ids[i::2] for i in range(2)]):print(len(r),flush=True)
        p.dump=lambda n,d:dump('helper_results.json',d)
        p.check()
