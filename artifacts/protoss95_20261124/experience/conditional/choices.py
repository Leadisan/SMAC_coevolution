"""Bind two game units and two targets at the first jointly reachable public window."""
from itertools import combinations
from math import dist

RADIUS={4:1.,73:.5,74:.625}
RANGE={4:7.,73:.1,74:6.}
MAX_HP={4:350.,73:150.,74:160.}
ARMS=['control']+[f'a{i}t{j}d{k}' for i in range(2) for j in range(2) for k in range(2)]
def ix(tag):return int(tag[1:])
def hp(unit):return unit[2]+unit[3]
def gap(a,b):return dist(a[1],b[1])-RANGE[a[0]]-RADIUS[a[0]]-RADIUS[b[0]]
def reachable(frame,a,e):
    us,fs=frame['allies'],frame['visible_enemies']
    return a in us and e in fs and bool(frame['masks'][ix(a)][6+ix(e)]) and gap(us[a],fs[e])<=.05
def compact(state,acts,step):
    def shrink(live):
        return {k:[u.get(key) for key in ('unit_type_id','position','health','shield','weapon_cooldown_loops')] for k,u in live.items() if u.get('alive',True)}
    us=shrink(state['allies']);foes=shrink(state['visible_enemies'])
    masks=[[False]*11 for _ in range(5)]
    for a in us:
        for e in foes:masks[ix(a)][6+ix(e)]=state['relations'][a][e]['smac_attack_available']
    return dict(step=step,allies=us,visible_enemies=foes,masks=masks,actions=acts)
def first_window(f):
    us,fs=f['allies'],f['visible_enemies']
    if not 2<=len(us)<=4 or len(fs)<2:return
    available={a:{e for e in fs if reachable(f,a,e)} for a in us if us[a][4]<=15}
    eligible=[(a,b,available[a]&available[b]) for a,b in combinations(available,2) if len(available[a]&available[b])>=2]
    if not eligible:return
    a,b,shared=min(eligible,key=lambda p:(max(us[p[0]][4],us[p[1]][4]),-len(p[2]),p[0],p[1]))
    actors=sorted([a,b],key=lambda a:(us[a][4],-hp(us[a])/MAX_HP[us[a][0]],a))
    def threatens(e):return sum(gap(fs[e],u)<=.05 for u in us.values())
    best=min(shared,key=lambda e:(-threatens(e),hp(fs[e]),e))
    other=min(shared-{best},key=lambda e:(hp(fs[e]),-threatens(e),e))
    targets=[best,other]
    feat={'own_n':len(us),'visible_n':len(fs),'shared_n':len(shared),'return_gap':threatens(best)-threatens(other),
          'target_hp_gap':hp(fs[best])-hp(fs[other]),'stage':f['step']}
    for i,a in enumerate(actors):
        u=us[a];act=f['actions'][ix(a)]
        feat.update({f'gun{i}_cooldown':u[4],f'gun{i}_hp_fraction':round(hp(u)/MAX_HP[u[0]],3),f'gun{i}_enemy_cover':sum(gap(v,u)<=.05 for v in fs.values()),
                     f'gun{i}_direct':int(act>=6),f'gun{i}_on_threat':int(act==6+ix(best)),f'gun{i}_giant':int(u[0]==4)})
    return {'actors':actors,'targets':targets,'features':feat,'step':f['step']}
def choose(tree,features):
    while 'field' in tree:tree=tree['left'] if features[tree['field']]<=tree['threshold'] else tree['right']
    return tree['arm']
def action(frame,bound,i,j):
    a,e=bound['actors'][i],bound['targets'][j]
    if reachable(frame,a,e) and frame['allies'][a][4]<=15:
        return ix(a),6+ix(e)
    return None
