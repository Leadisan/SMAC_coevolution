"""Legal, pre-intervention features shared by offline fitting and SC2 deployment."""
from math import dist
def compact_state(s):
    return ({a:[v['unit_type_id'],v['position'],v['health'],v['weapon_cooldown_loops']] for a,v in s['allies'].items() if v['alive']},
            {e:[v['unit_type_id'],v['position'],v['health'],None] for e,v in s['visible_enemies'].items() if v['alive']})
def features(own,foes,base,alt,step,spread):
    changed=[i for i,(x,y) in enumerate(zip(base,alt)) if x!=y]
    assert changed
    actor='u'+str(changed[0]);u=own[actor];g=[v for v in own.values() if v[0]!=54];f=[v for v in foes.values() if v[0]!=54]
    reach=lambda p,q:(5 if p[0]==48 else 6)+(.375 if p[0]==48 else .5625)+(.375 if q[0]==48 else .5625)
    def gap(x,y):return dist(x[1],y[1])-reach(x,y)
    hpmax={48:45,51:125,54:150}
    return dict(med=sum(v[0]==54 for v in own.values()),guns=len(g),marauder=sum(v[0]==51 for v in g),foes=len(f),spread=int(spread),step=step,
                count=len(changed),kind=u[0],hp=u[2]/hpmax[u[0]],cd=u[3],old_group=0 if base[changed[0]]==1 else (1 if base[changed[0]]<6 else 2),
                new_group=0 if alt[changed[0]]==1 else (1 if alt[changed[0]]<6 else 2),
                range=sum(gap(u,w)<=0 for w in f),threat=sum(gap(w,u)<=0 for w in f),nearest=min((dist(u[1],w[1]) for w in f),default=50),
                cheap=min((w[2] for w in f),default=150), nearest_medic=min((dist(u[1],w[1]) for w in own.values() if w[0]==54),default=45),
                guns_in_contact=sum(any(gap(v,w)<=0 for w in f) for v in g), allies_weak=sum(v[2]/hpmax[v[0]]<.55 for v in g))
def prediction(tree,obs):
    while 'feature' in tree:tree=tree['left'] if obs[tree['feature']]<=tree['threshold'] else tree['right']
    return tree['vote']
