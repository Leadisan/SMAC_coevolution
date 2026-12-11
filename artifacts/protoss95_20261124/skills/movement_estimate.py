"""Inputs shared by the native-movement regression fit and its game-time executor."""
import math
DIRS={2:(0,1),3:(0,-1),4:(1,0),5:(-1,0)}
SPEED={73:1.125,74:1.4765625,4:1.125}
RADIUS={73:.5,74:.625,4:1.}
FEATURES=['kind','continued','previous_parallel','previous_lateral','ally_clearance','enemy_clearance','nearest_kind','blocker_parallel','blocker_lateral','left_clearance','right_clearance','crowd_forward','crowd_near','wall']

def observe(f):
    return {a:(v[0],tuple(v[1])) for group in ('allies','visible_enemies') for a,v in f[group].items() if v[2]>0}
def public(s):
    return {a:(v['unit_type_id'],tuple(v['position'])) for group in ('allies','visible_enemies') for a,v in s[group].items() if v.get('alive',True)}
def features(now,prev,commands,a,act):
    kind,p=now[a];vx,vy=DIRS[act];perp=(-vy,vx);old=prev.get(a,(kind,p))[1]
    dx,dy=p[0]-old[0],p[1]-old[1]
    scalar=dx*vx+dy*vy;side=dx*perp[0]+dy*perp[1]
    free={'u':4.,'e':4.};closest=4.;nk=0;nbx=nby=0.;land=[4.,4.];nfront=nearby=0
    for b,(bk,q) in now.items():
        if b==a:continue
        dx,dy=q[0]-p[0],q[1]-p[1];along=dx*vx+dy*vy;across=dx*perp[0]+dy*perp[1]
        r=RADIUS[kind]+RADIUS[bk]
        if abs(across)<r+1.6 and -.3<=along<3.3:nearby+=1
        if along<=-.05 or along>=5:continue
        if abs(across)<r:
            gap=along-math.sqrt(max(0.,r*r-across*across))
            free[b[0]]=min(free[b[0]],gap)
            if gap<1.3:nfront+=1
            if gap<closest:
                closest=gap;nk=bk;op=prev.get(b,(bk,q))[1]
                nbx=(q[0]-op[0])*vx+(q[1]-op[1])*vy
                nby=(q[0]-op[0])*perp[0]+(q[1]-op[1])*perp[1]
        if along<2:land[int(across>0)]=min(land[int(across>0)],abs(across)-r)
    wall=(32-p[0] if vx>0 else p[0]) if vx else (32-p[1] if vy>0 else p[1])
    return [kind,int(commands.get(a)==act),scalar,side,free['u'],free['e'],nk,nbx,nby,*land,nfront,nearby,wall]
def predict(tree,vector):
    while 'mean' not in tree:
        tree=tree['left'] if vector[tree['feature']]<=tree['threshold'] else tree['right']
    return tree['mean']
