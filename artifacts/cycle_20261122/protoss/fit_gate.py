"""Three bootstrap seeds, development-panel cross-validation, default keeps confirmed cover."""
from history import *
from release_features import describe,criterion
import random,itertools
GRID={'health_fraction':[.25,.4,.6,.8],'available_support':[1.,2.,3.],'own_cd':[.1,8.,16.,23.],'recent_loss':[15.,22.,30.,36.],'front_ranged':[.5],'front_giant':[.5],'threats':[2,3,4],'nearest_ally':[1.5,3.,5.],'edge_distance':[3.,6.,9.],'target_hp':[40,100,160],'old_stop':[.5],'current_shot':[.5],'already_focus':[0,1,2],'ready_partners':[0,1,2],'near_buddies':[0,1,2],'reprisal':[1,2,3],'wounded_allies':[0,1,2],'giant_cd':[8.,16.],'members':[3,4],'step':[8,12,18,25]}
RULES=[dict(feature=f,threshold=t,le=b) for f,ts in GRID.items() for t in ts for b in (False,True)]
SEEDS=(31,53,79)
def data():
 rows=[]
 for s in ('D','V','X'):
    m=native.read(OLD/f'manifests/{s}.json');
    for i,ep in enumerate(m['episodes'],1):
        if 'colossus' not in ep['episode_config']['team_gen']['ally_team']:continue
        def get(a):return fetch(s,a,i,True,OLD) or fetch(s,a,i,True,SPEC)
        base,bt=get('blend');cover,ct=get('covered_blend');pr={}
        for j,(b,c) in enumerate(zip(bt,ct)):
            assert b['before']==c['before']
            if b['actions']!=c['actions']:
                a=next(k for k in b['allies'] if b['actions'][int(k[1:])]!=c['actions'][int(k[1:])]);f=describe(b,pr,a,b['actions'],c['actions']);break
            pr=b['allies']
        else:continue
        rows.append(dict(s=s,i=i,features=f,reward=int(base['outcome']=='win')-int(cover['outcome']=='win'),base=cover['outcome'],alt=base['outcome']))
 return rows

def select(rows,seed):
 rng=random.Random(seed);z=[]
 for key in sorted({x['s'] for x in rows}):
    g=[r for r in rows if r['s']==key];z.extend(rng.choices(g,k=len(g)))
 best=(0,None)
 for rule in RULES:
    active=[r for r in z if criterion(rule,r['features'])]; outcomes=[r['reward'] for r in active];g=outcomes.count(1);l=outcomes.count(-1)
    if len(active)<5 or g<2:continue
    score=g-l-.8*math.sqrt(g+l)-.28-.001*len(active)
    if score>best[0]:best=(score,rule)
 return best[1]

def evaluate(rules,rows):
 x=[r['reward'] for r in rows if sum(criterion(rule,r['features']) for rule in rules)>=2];return dict(acted=len(x),gains=x.count(1),losses=x.count(-1),net=sum(x))
if __name__=='__main__':
 rows=data();folds={}
 for val in ('D','V','X'):
    trained=[select([r for r in rows if r['s']!=val],k) for k in SEEDS];folds[val]=dict(rules=trained,validation=evaluate(trained,[r for r in rows if r['s']==val]))
 rules=[select(rows,k) for k in SEEDS];out=dict(rules=rules,full=evaluate(rules,rows),by_panel={s:evaluate(rules,[r for r in rows if r['s']==s]) for s in ('D','V','X')},folds=folds,seeds=SEEDS,scope='Use development outcomes only, real distinct first command, whole-game reward of withholding all cover. Bootstrap on games stratified by development panel. Veto only when two of three runs agree. Independent verify required.')
 native.write(HERE/'giant_model.json',out);(HERE/'reports'/'giant_training_rows.json').write_text(json.dumps(rows,separators=(',',':')));print(out)
