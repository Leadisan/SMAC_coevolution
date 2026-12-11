"""Three-seed option policy for a fixed real retreat decision, leave-one-development-panel-out."""
from history import *
from public import *
import random
OPTIONS=('base','relay_pulse','relay_hold','relay_delay','relay_fire'); SEEDS=(31,53,79)
GRID={'ready':[.5],'old_stationary':[.5],'old_shoot':[.5],'solo_fire':[.5],'support_command':[.5],'support_ready':[.5],'partner_range_gap':[0.,1.5,3.],'partner_distance':[2.,5.,8.],'actor_range_gap':[0.,1.5],'health':[90.,125.],'exposed':[1,2,3],'partner_count':[0,1,2],'age':[7,14],'boundary':[3.,6.],'distance_change':[-.2,.2]}

def describe(row,previous,a,e,b):
 u=row['allies'][a];v=row['visible_enemies'][e];h=row['allies'][b];act=row['actions'][idx(a)];xy=u[1];op=v[1];prev=next((w for w in [previous.get(e)] if w),None);motion=dist(xy,prev[1])-dist(xy,op) if prev else 0
 return dict(ready=int(u[4]<=8),old_stationary=int(act==1),old_shoot=int(act>=6),solo_fire=int(gap(u,v)<=0 and u[4]<=8 and (act==1 or act==6+idx(e))),support_command=int(legal(row,b,e)),support_ready=int(h[4]<=8),partner_range_gap=gap(h,v),partner_distance=dist(xy,h[1]),actor_range_gap=gap(u,v),health=total(u),exposed=sum(gap(w,u)<=.25 for w in row['visible_enemies'].values()),partner_count=sum(legal(row,z,e) for z in row['allies'] if z!=a),age=row['step'],boundary=min(*xy,32-xy[0],32-xy[1]),distance_change=motion)

def collect():
 out=[]
 for s in ('D','V','X','Y'):
    split='arch_'+s;m=native.read(native.manifest(split))
    for i,ep in enumerate(m['episodes'],1):
        team=ep['episode_config']['team_gen']['ally_team'];ps=ep['episode_config']['ally_start_positions']['item'];
        if 'colossus' in team or team.count('stalker')<4 or max(dist(a,b) for a in ps for b in ps)<=6:continue
        old,bt=archived(s,i,'expanded',True);cl={name:fetch(split,name,i,True) for name in OPTIONS[1:]}
        if not all(cl.values()):raise RuntimeError(('incomplete',s,i))
        z=next(((j,x['tactic']) for j,x in enumerate(cl['relay_hold'][1]) if x.get('tactic',{}).get('event')=='front_to_partner'),None)
        if z:
            j,ev=z;row=bt[j];assert all(tr[1][j]['before']==row['before'] for tr in cl.values());f=describe(row,bt[j-1]['visible_enemies'] if j else {},ev['actor'],ev['pursuer'],ev['partner'])
        else:
            assert all(x[0]['outcome']==old['outcome'] for x in cl.values());f=None
        out.append(dict(split=s,i=i,features=f,values={'base':int(old['outcome']=='win'),**{a:int(x[0]['outcome']=='win') for a,x in cl.items()}}))
 return out

def route(tree,f):return tree if isinstance(tree,str) else tree['left'] if f[tree['feature']]<=tree['threshold'] else tree['right']
def choose(trees,f):
 if f is None:return 'base'
 votes=[route(t,f) for t in trees];return max(OPTIONS,key=lambda a:(votes.count(a),a=='base',-OPTIONS.index(a))) if max(votes.count(a) for a in OPTIONS)>=2 else 'base'
def score(rows,trees):
 d=[r['values'][choose(trees,r['features'])]-r['values']['base'] for r in rows];return dict(n=len(rows),gains=d.count(1),losses=d.count(-1),net=sum(d))
def fit(rows,seed):
 rng=random.Random(seed);sample=[]
 for split in sorted(set(r['split'] for r in rows)):
    group=[r for r in rows if r['split']==split and r['features']];sample+=rng.choices(group,k=len(group)) if group else []
 def leaf(group):
    best=(0.,'base')
    for arm in OPTIONS[1:]:
        d=[r['values'][arm]-r['values']['base'] for r in group];g=d.count(1);l=d.count(-1);net=g-l-.65*math.sqrt(g+l)-.2
        if len(d)>=4 and net>best[0]:best=net,arm
    return best
 value,tree=leaf(sample)
 for key,thres in GRID.items():
    for th in thres:
        one=leaf([r for r in sample if r['features'][key]<=th]);two=leaf([r for r in sample if r['features'][key]>th]);v=one[0]+two[0]-1.2
        if one[1]!=two[1] and v>value:value=v;tree={'feature':key,'threshold':th,'left':one[1],'right':two[1]}
 return tree
if __name__=='__main__':
 rows=collect();trees=[fit(rows,s) for s in SEEDS];fold={}
 for p in ('D','V','X','Y'):
    t=[fit([r for r in rows if r['split']!=p],k) for k in SEEDS];fold[p]=dict(models=t,check=score([r for r in rows if r['split']==p],t))
 native.write(HERE/'relay_models.json',dict(training_seeds=SEEDS,trees=trees,training=score(rows,trees),crossvalidation=fold,scenes=rows));print(trees,score(rows,trees),{k:v['check'] for k,v in fold.items()})
