import datetime,json,os,sys
from pathlib import Path
from concurrent.futures import ProcessPoolExecutor
HERE=Path(__file__).resolve().parent
PARENT=HERE.parent
sys.path.insert(0,str(PARENT))
from experiment import native,digest,write,ROOT,PREVIOUS
from attribution import reusable_engine
from audit import read,get_trace
from second_lane import choose
native.HERE=HERE;os.environ['TMPDIR']=str(HERE/'tmp')
def prep():
    for d in ['panels','locks','tmp']:(HERE/d).mkdir(exist_ok=True)
    selected=[];inventory=[]
    for stage,games,paneldir in [('Dev',PARENT/'games/Dev',PARENT/'panels'),('R5',PREVIOUS/'games/R5',PREVIOUS/'panels')]:
        for i,ep in enumerate(read(paneldir/(stage+'.json'))['episodes'],1):
            branch='join_line' if stage=='Dev' or 'medivac' in ep['episode_config']['team_gen']['ally_team'] else 'champ'
            src=games/branch/f'{i:03}';r=read(src/'result.json');tr=get_trace(src/'trace.json.gz')
            opp=None
            for row in tr:
                proposed=choose(row,row['actions'])
                if proposed:opp=dict(step=row['step'],actor=proposed[0],partner=proposed[1],target=proposed[2],new=proposed[3]);break
            entry=dict(seed=r['seed'],old=r['outcome'],source=str(src),opportunity=opp)
            inventory.append(entry)
            if opp:selected.append((ep,entry))
    header=read(PARENT/'panels/Dev.json');header['episodes']=[x[0] for x in selected];header['sha256']=native.digest(header['episodes'])
    write(HERE/'panels/Opportunity.json',header);write(HERE/'development_scan.json',inventory)
    cfg=native.load_config(5,'terran');cfg['unit_balance']='native'
    for j in range(3):
        m=native.generate_manifest(cfg,12,284200000+1000*j);native.validate_manifest(m)
        write(HERE/'panels'/f'Fresh{j+1}.json',m)
    for name in ['join_line','second_lane']:
        l=read(PARENT/'locks/join_line.json')
        for file in [HERE/'round2.py',HERE/'second_lane.py',PARENT/'features.py',PARENT/'attribution.py']:
            l[str(file.relative_to(ROOT))]=digest(file)
        write(HERE/'locks'/(name+'.json'),l)
    freeze=HERE/'freeze.json'
    if not freeze.exists():
        assert not list((HERE/'games').glob('*/*/*/result.json'))
        write(freeze,dict(at=datetime.datetime.now(datetime.timezone.utc).isoformat(),opportunity_games=len(selected),scan=len(inventory),
             rule='Require no ready two-shooter common legal ground target. One partner is currently ready and ordered to a legal ground target. One healthy (>=70%), uninjured by this rule in the sense of no protected ready shot, helper is not already able to order the target or projected to reach on its old order. A cardinal step puts target within native command-center range with no new visible ground threat identity and no predicted teammate overlap. Do this only once. Do not use future first casualty in execution.',
             choice='All development openings with an opportunity; replay every such seed in both arms, stratify by original full-game outcome. No fit on replays. Next 36 frozen paired openings, 12 per seed group. If zero eligible developer opportunities, terminate and retain baseline.',
             source=digest(HERE/'second_lane.py'),runner=digest(HERE/'round2.py'),manifests={p.stem:digest(p) for p in (HERE/'panels').glob('*.json')}))
    return len(selected)
def chunk(jobs):
    with reusable_engine():
        for split,arm,i in jobs:
            for path,h in read(HERE/'locks'/(arm+'.json')).items():
                assert digest(ROOT/path)==h,path
            native.retry((split,arm,i))
    return len(jobs)
if __name__=='__main__':
    n=prep()
    print('opportunities',n,flush=True)
    if not n or len(sys.argv)<2:sys.exit()
    fold=sys.argv[1];stages={'Opportunity':n} if fold=='dev' else {f'Fresh{i+1}':12 for i in range(3)}
    jobs=[(s,a,i) for s,m in stages.items() for i in range(1,m+1) for a in ['join_line','second_lane']]
    with ProcessPoolExecutor(int(sys.argv[2])) as ex:
        vals=list(ex.map(chunk,[jobs[k:k+8] for k in range(0,len(jobs),8)]));print(sum(vals))
