"""Common-random-number tournament on fresh natural development openings for each generation."""
from pathlib import Path
import hashlib,json,random,time,sys,subprocess
from collections import Counter
HERE=Path(__file__).resolve().parent;H=HERE.parent
sys.path.insert(0,str(H/'trials'));import run
BASE='shot_history_safe'
SPACE=([0.,.2,.4,.65,.85],[24,32,40,48],[7.,11.,16.,23.,30.],[.5,1.75,4.,7.],[0.,4.,9.,16.])
PARAMS=['terminal_geometry_mix','horizon_simulator_loops','minimum_projected_gain','joint_reassignment_cost','ready_release_cancellation_cost']
def name(par):return 'nativeopt_'+hashlib.sha256(json.dumps(par).encode()).hexdigest()[:10]
def save(p,v):run.n.write(p,json.loads(json.dumps(v)))
def setup():
    (HERE/'members').mkdir(exist_ok=True);cfg=run.n.read(run.n.manifest('train1'))['env_args']
    taken=set();configs=set()
    for p in (H/'trials/manifests').glob('*.json'):
        if p.name.startswith('population'):continue
        for e in run.n.read(p)['episodes']:taken.add(e['sc2_seed']);configs.add(e['sha256'])
    panels={}
    for i in range(4):
        s='population_train'+str(i+1);seed=296010000+i*1000;m=run.generate_manifest(cfg,32,seed);run.validate_manifest(m)
        for e in m['episodes']:
            assert e['sc2_seed'] not in taken and e['sha256'] not in configs
            taken.add(e['sc2_seed']);configs.add(e['sha256'])
        save(run.n.manifest(s),m);panels[s]=m['sha256']
    save(HERE/'protocol.json',dict(parameter_names=PARAMS,search_space=SPACE,
         objective='paired terminal wins; tied branches use final allied survivors and retain prior champion when effectively identical',
         rounds=panels,development_only=True,heldout='finalist requires independent natural screening before formal admission'))
def register(v):
    id=name(v);p=HERE/'members'/(id+'.json')
    save(p,dict(parameters=v,meaning=PARAMS))
    run.register(id,HERE/'deploy.py',id,[p,HERE/'search.so',HERE/'build.py',H/'value/geometry.inc',H/'value/weights.json',H/'trials/clock/policy.py',H/'trials/clock/clock_model.so'])
    return id
def score(s,id):
    rows=[]
    for i in range(1,33):
        home=run.n.home(s,id,i);c=run.n.read(home/'complete.json');r=run.n.read(home/str(c['attempt'])/'result.json')['episode']
        info=r['info'];rows.append((r['sc2_seed'],int(r['outcome']=='win'),int(info.get('dead_enemies',0))-int(info.get('dead_allies',0))))
    return rows
def select(g,elite):
    rs=random.Random(317+g)
    if g==0:
        return [[.4,32,16.,1.75,0.],[.2,40,11.,1.75,4.],[.65,32,23.,4.,9.],[.4,48,16.,.5,0.],[0.,24,7.,4.,16.]]
    choices=list(elite)
    while len(choices)<5:
        p=list(rs.choice(elite));j,k=rs.sample(range(5),2)
        for i in (j,k):p[i]=rs.choice([v for v in SPACE[i] if v!=p[i]])
        if p not in choices:choices.append(p)
    return choices
def main():
    setup();elite=[]
    for g in range(4):
        s='population_train'+str(g+1);p=HERE/(s+'.json')
        if p.exists():elite=run.n.read(p)['elite'];continue
        params=select(g,elite);members=[register(v) for v in params]
        for attempt in range(3):
            try:run.play([s],[BASE]+members,max(1,4-attempt),1,32,None);break
            except Exception:
                if attempt==2:raise
                time.sleep(4)
        old=score(s,BASE);stats={}
        for id in members:
            curr=score(s,id);assert [x[0] for x in old]==[x[0] for x in curr]
            stats[id]=dict(wins=sum(w for _,w,_ in curr),oldwins=sum(w for _,w,_ in old),
                           rescue=sum(b[1]>a[1] for a,b in zip(old,curr)),cost=sum(b[1]<a[1] for a,b in zip(old,curr)),
                           unit_margin=sum(m for _,_,m in curr))
        order=sorted(range(len(params)),key=lambda i:(-stats[members[i]]['wins'],-stats[members[i]]['unit_margin'],i))
        elite=[params[i] for i in order[:2]]
        save(p,dict(panel=s,params=params,members=members,results=stats,elite=elite))
        print(s,stats,flush=True)
if __name__=='__main__':main()
