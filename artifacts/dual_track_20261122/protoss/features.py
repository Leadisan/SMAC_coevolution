"""Public first-disagreement features for the frozen library commitment tree."""
from math import dist
SIZES = {4:1.0,73:.5,74:.625}
REACH = {4:7.0,73:.1,74:6.0}
LIMIT = {4:350,73:150,74:160}
DIR = {2:(0,1),3:(0,-1),4:(1,0),5:(-1,0)}

def gap(u,v,position=None):
    return dist(position if position is not None else u[1],v[1])-REACH[u[0]]-SIZES[u[0]]-SIZES[v[0]]

def hp(u):
    return u[2]+u[3]

def nearby(row, actor):
    return sum(gap(v,row['allies'][actor])<=.05 for v in row['visible_enemies'].values())

def extract(row,old,proposed,arm):
    us=row['allies'];targets=row['visible_enemies']
    changed=[a for a in us if old[int(a[1:])]!=proposed[int(a[1:])]]
    actor=min(changed,key=lambda a:(us[a][4],hp(us[a]),a));i=int(actor[1:]);u=us[actor];cmd=proposed[i]
    target='e'+str(cmd-6) if cmd>=6 else None
    if target not in targets:
        prior='e'+str(old[i]-6) if old[i]>=6 else None
        target=prior if prior in targets else min(targets,key=lambda e:gap(u,targets[e]),default=None)
    v=targets.get(target)
    ngap=gap(u,v) if v else 30.
    return {'package_duo':int(arm=='duo_chain'),'actors':len(changed),'alive':len(us),'foes':len(targets),'step':row['step'],'type':u[0],'life':round(hp(u)/LIMIT[u[0]],3),'own_reload':u[4],'return_sources':nearby(row,actor),'new_is_shot':int(cmd>=6),'new_is_stop':int(cmd==1),'old_is_shot':int(old[i]>=6),'target_life':round(hp(v)/LIMIT[v[0]],3) if v else 1.,'target_type':v[0] if v else 0,'target_gap':round(ngap,3),'backing':sum(a!=actor and gap(w,v)<=.05 and w[4]<=8 for a,w in us.items()) if v else 0},actor,target

def leaf(tree,features):
    while 'feature' in tree:
        tree=tree['left' if features[tree['feature']]<=tree['threshold'] else 'right']
    return tree
