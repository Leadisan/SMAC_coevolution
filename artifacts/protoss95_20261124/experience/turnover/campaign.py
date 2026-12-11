"""Evaluate a frozen replacement target intervention from identical complete SC2 openings."""
from pathlib import Path
from collections import Counter
import gzip,json,os,sys,time,itertools
from concurrent.futures import ProcessPoolExecutor
HERE=Path(__file__).resolve().parent;H=HERE.parents[1];ROOT=H.parents[1]
sys.path.insert(0,str(H/'trials'))
import run as native_run
sys.path.insert(0,str(HERE.parent/'conditional'))
import importlib.util
spec=importlib.util.spec_from_file_location('turnover_options',HERE/'skill.py');policy=importlib.util.module_from_spec(spec);spec.loader.exec_module(policy)
spec=importlib.util.spec_from_file_location('turnover_local_tree',HERE.parent/'conditional/fit.py');fit=importlib.util.module_from_spec(spec);spec.loader.exec_module(fit)
n=native_run.n;runner=native_run.runner;n.HERE=runner.HERE=HERE
os.environ['TMPDIR']=str(HERE/'tmp')
BASE='shot_history_safe'
VALID=['reserve1','reserve2','reserve3']
STAGES=[f'train{i}' for i in (1,2,3)]+[f'trainextra{i}' for i in (1,2,3)]
FIELDS=dict(stage=[12,20,32,45],alive=[3,4],foes=[2,3,4],hits_to_loss=[.8,1.3,1.8],threats=[1,2],weak_hp=[.4,.65],spare_advantage=[.25,.45],entry_distance=[.5,1.25,2.1],nearest_victim=[0],weak_cooling=[0],helper_cooling=[0],weak_shot=[0],helper_shot=[0],enemy_melee=[0])
def tr(path):
    with gzip.open(path,'rt') as fd:return list(map(json.loads,fd))
def episode(directory):
    m=n.read(directory/'complete.json');path=directory/str(m['attempt'])/'result.json';assert n.sha(path)==m.get('sha',m.get('result'))
    a=n.read(path);assert a['trace_sha']==n.sha(path.with_name('trace.jsonl.gz')) and a['episode']['complete'] and a['episode']['balance_audit']['passed']
    return path,a['episode'],tr(path.with_name('trace.jsonl.gz'))
def register(a):
    lock=n.read(H/'trials/arms'/f'{BASE}.json');lock.update(module=str((HERE/'skill.py').relative_to(ROOT)),variant=a)
    for p in [HERE/'skill.py',HERE.parent/'conditional/choices.py']+([HERE/'tree.json'] if a=='turnover_tree' else []):lock['sources'].update(n.frozen(p))
    n.write(n.arm_path(a),lock);n.verify(lock['sources'])
def bind(t):return next((b for f in t if (b:=policy.bind(f))),None)
def actions(f,entered,a):
    cs=policy.act_bound(f,entered,a)
    return [(policy.ix(k),v) for k,v in cs.items() if f['actions'][policy.ix(k)]!=v]
def predicted(t,b,a):
    for j in range(b['step']-1,min(len(t),b['step']+2)):
        c=sorted(actions(t[j],b,a))
        if c:return [j+1,*[list(v) for v in c]]
    return None
def diff(t,r):
    for f,g in zip(t,r):
        assert all(f[k]==g[k] for k in ('step','before','allies','visible_enemies','masks','p0'))
        z=[[i,v] for i,(u,v) in enumerate(zip(f['actions'],g['actions'])) if u!=v]
        if z:return [f['step'],*z]
    assert len(t)==len(r)
    return None
def init():
    for k in ('manifests','games','arms','tmp'):(HERE/k).mkdir(exist_ok=True)
    n.write(n.arm_path(BASE),n.read(H/'trials/arms'/f'{BASE}.json'))
    for a in policy.ARMS:register(a)
    seeds=set();configs=set()
    for p in (H/'trials/manifests').glob('*.json'):
        for e in n.read(p)['episodes']:seeds.add(e['sc2_seed']);configs.add(e['sha256'])
    cfg=n.read(H/'trials/manifests/train1.json')['env_args']
    for i,s in enumerate(VALID):
        m=native_run.generate_manifest(cfg,40,296240000+i*1000);native_run.validate_manifest(m)
        assert not seeds.intersection(e['sc2_seed'] for e in m['episodes']) and not configs.intersection(e['sha256'] for e in m['episodes'])
        n.write(n.manifest(s),m)
    rows=[];allrows=[]
    for s in STAGES:
        m=n.read(H/'trials/manifests'/f'{s}.json');n.write(n.manifest(s),m)
        for i in range(1,len(m['episodes'])+1):
            directory=H/'trials/games'/s/BASE/f'{i:03}';path,ep,t=episode(directory)
            b=bind(t);r=dict(seed=ep['sc2_seed'],split=s,scene=i,anchor=b,outcome=ep['outcome'],path=str(path.relative_to(ROOT)))
            allrows.append({k:v for k,v in r.items() if k!='anchor'}|dict(eligible=bool(b)))
            if not b:continue
            r['branches']={a:v for a in policy.ARMS[1:] if (v:=predicted(t,b,a))}
            rows.append(r)
    n.write(HERE/'all_development.json',allrows);n.write(HERE/'train_spec.json',rows)
    n.write(HERE/'protocol.json',dict(baseline=BASE,denominator=len(allrows),opportunities=len(rows),physical=sum(len(r['branches']) for r in rows),controls=sum(i%13==0 for i,r in enumerate(rows)),initial={'win_loss':dict(Counter(r['outcome'] for r in allrows)),'window':dict(Counter(r['outcome'] for r in rows))},fields=FIELDS,arms=policy.ARMS,independent=VALID,seed_ranges=[296240000,296241000,296242000],primary='native wins, matched control and frozen depth<=3 actor/condition tree, no-op openings counted; enemy replay labels for retrospective auditing only'))
    print(n.read(HERE/'protocol.json'),flush=True)
def trainjobs(rows):
    return [(r['split'],a,r['scene']) for i,r in enumerate(rows) for a in [*r['branches'],*(['control'] if i%13==0 else [])]]
def jobs(x,workers):
    todo=[j for j in x if not (n.home(*j)/'complete.json').exists()]
    chunks=[todo[i:i+6] for i in range(0,len(todo),6)]
    with ProcessPoolExecutor(workers) as ex:list(ex.map(native_run.batch,chunks))
def get(s,a,i):
    path,ep,t=episode(n.home(s,a,i));assert n.read(path)['arm_sha']==n.sha(n.arm_path(a));return path,ep,t
def check(r,a):
    p=ROOT/r['path'];base=n.read(p)['episode'];t=tr(p.with_name('trace.jsonl.gz'))
    np,ep,x=get(r['split'],a,r['scene'])
    assert all(ep[k]==base[k] for k in ('sc2_seed','scenario_sha256','initial_state_sha256'))
    q=diff(t,x);assert q==r['branches'].get(a),(r['seed'],a,q,r['branches'].get(a))
    b=r['anchor'];assert x[b['step']-1]['tactic']['binding']==b,(r['seed'],x[b['step']-1]['tactic']['binding'],b)
    if not q:assert ep['outcome']==base['outcome']
    return ep['outcome'],str(np.relative_to(ROOT))
def smoke():
    rows=n.read(HERE/'train_spec.json');sel={}
    for a in policy.ARMS[1:]:
        x=next((r for r in rows if a in r['branches'] and r['seed'] not in sel),None)
        if x:sel[x['seed']]=(x,a)
    jobs([(r['split'],a,r['scene']) for r,a in sel.values()],1)
    for r,a in sel.values():check(r,a)
    n.write(HERE/'smoke.json',{'fully_matched':[{'seed':r['seed'],'arm':a} for r,a in sel.values()]})
def fit_data():
    rows=n.read(HERE/'train_spec.json')
    for i,r in enumerate(rows):
        r['outcomes']={a:r['outcome'] for a in policy.ARMS};r['paths']={}
        for a in [*r['branches'],*(['control'] if i%13==0 else [])]:r['outcomes'][a],r['paths'][a]=check(r,a)
    n.write(HERE/'matrix.json',rows)
    fit.ARMS=policy.ARMS;fit.FIELDS=FIELDS
    tree=fit.train(rows);static=fit.best(rows)[1]['arm'];n.write(HERE/'tree.json',tree)
    hold=[]
    for s in STAGES:
        other=fit.train([r for r in rows if r['split']!=s])
        for r in rows:
            if r['split']==s:hold.append((r['outcome']=='win',r['outcomes'][policy.choice.choose(other,r['anchor']['features'])]=='win'))
    scores={a:fit.performance(rows,lambda _:a) for a in policy.ARMS}
    scores['tree']=fit.performance(rows,lambda r:policy.choice.choose(tree,r['anchor']['features']));scores['oof']=fit.metrics(hold)
    register('turnover_tree')
    n.write(HERE/'fit.json',dict(metrics=scores,static=static,empirical_rescued=[r['seed'] for r in rows if r['outcome']!='win' and 'win' in r['outcomes'].values()]))
    n.write(HERE/'lock.json',dict(time=n.utc(),static=static,arms={a:n.sha(n.arm_path(a)) for a in (BASE,'turnover_tree',static)},panels={s:n.sha(n.manifest(s)) for s in VALID}))
    print(scores,flush=True)
def validate(workers):
    lock=n.read(HERE/'lock.json')
    assert all(n.sha(n.arm_path(a))==key for a,key in lock['arms'].items())
    assert all(n.sha(n.manifest(s))==key for s,key in lock['panels'].items())
    jobs([(s,a,i) for s in VALID for i in range(1,41) for a in lock['arms']],workers)
def audit():
    lock=n.read(HERE/'lock.json');tree=n.read(HERE/'tree.json');rows=[]
    for s in VALID:
        for i in range(1,41):
            p,ep,t=get(s,BASE,i);b=bind(t);row=dict(split=s,scene=i,seed=ep['sc2_seed'],initial=ep['initial_state_sha256'],outcome=ep['outcome'],bound=b,arms={})
            for a in ('turnover_tree',lock['static']):
                z,new,x=get(s,a,i);assert ep['initial_state_sha256']==new['initial_state_sha256'] and ep['sc2_seed']==new['sc2_seed']
                choice=policy.choice.choose(tree,b['features']) if b and a=='turnover_tree' else a
                actual=diff(t,x);assert actual==(predicted(t,b,choice) if b else None)
                row['arms'][a]=dict(assignment=choice,outcome=new['outcome'],difference=actual,path=str(z.relative_to(ROOT)))
            rows.append(row)
    assert len({r['seed'] for r in rows})==120
    out={}
    for a in ('turnover_tree',lock['static']):
        out[a]={}
        for scope in ('all',*VALID):
            g=[r for r in rows if scope=='all' or scope==r['split']];out[a][scope]={**fit.metrics((r['outcome']=='win',r['arms'][a]['outcome']=='win') for r in g),'windows':sum(bool(r['bound']) for r in g),'changed':sum(bool(r['arms'][a]['difference']) for r in g)}
    n.write(HERE/'validation_games.json',rows);n.write(HERE/'validation_result.json',out);print(out,flush=True)
if __name__=='__main__':
    name=sys.argv[1];workers=int(sys.argv[2]) if len(sys.argv)>2 else 2
    if name=='init':init()
    if name=='smoke':smoke()
    if name=='train':jobs(trainjobs(n.read(HERE/'train_spec.json')),workers)
    if name=='fit':fit_data()
    if name=='validation':validate(workers)
    if name=='audit':audit()
