"""Shared public-frame encoder. Each action is represented by its consequences for the five units."""
import math

# Unit ids are the canonical SC2 types emitted by the bridge.
STATS={73:(150,.10,.50),74:(160,6.,.625),4:(350,7.,1.)}
DIR={2:(0,1),3:(0,-1),4:(1,0),5:(-1,0)}

def distance(p,q):
    return math.hypot(p[0]-q[0],p[1]-q[1])

def reach(a,b):
    return STATS[a[0]][1]+STATS[a[0]][2]+STATS[b[0]][2]

def shot(a,b):
    if a[0]==73:return 16.
    if a[0]==74:return 13. if b[0]==73 else 18.
    return 30. if b[0]==73 else 20.

def observe(s):
    def unit(u,ours):
        return [u['unit_type_id'],[round(v,3) for v in u['position']],
                round(u['health'],3),round(u['shield'],3),
                round(u['weapon_cooldown_loops'],3) if ours else None]
    return {'allies':{k:unit(u,True) for k,u in s['allies'].items() if u['alive']},
            'visible_enemies':{k:unit(u,False) for k,u in s['visible_enemies'].items()}}
def soft(gap):
    return min(1.,max(0.,1.-max(0.,gap)/3.))
def features(f,actions):
    us,vs=f['allies'],f['visible_enemies']
    # Every block describes the actor and the shoot-or-move tradeoff at this decision.
    parts=[[0.]*12 for _ in range(4)]
    hits={k:[] for k in vs}
    for k,u in us.items():
        a=actions[int(k[1:])];p=u[1];hp=(u[2]+u[3])/STATS[u[0]][0]
        if a in DIR:
            dx,dy=DIR[a];q=(p[0]+dx,p[1]+dy)
        else:q=p
        cd=min(1.,max(0.,1.-u[4]/14.))
        def profile(p):
            own=max((soft(distance(p,v[1])-reach(u,v)) for v in vs.values()),default=0)
            incoming=sum(soft(distance(p,v[1])-reach(v,u))*shot(v,u)/20. for v in vs.values())
            gap=min((distance(p,b[1]) for j,b in us.items() if j!=k),default=0.)
            return own,incoming,gap
        before=profile(p);after=profile(q)
        t=vs.get('e'+str(a-6)) if a>=6 else None
        attack=physical=finish=mass=0.
        if t:
            gap=distance(p,t[1])-reach(u,t);physical=soft(gap);attack=1.
            damage=shot(u,t);eff=(t[2]+t[3])
            finish=min(1.,damage/max(1.,eff))*physical
            mass=(sum(distance(v[1],t[1])<=2.5 for v in vs.values())-1) if u[0]==4 else 0.
            hits['e'+str(a-6)].append(damage*physical*cd)
        row=[attack*cd,physical*cd,finish*cd,mass*physical*cd,
             float(a in DIR),float(a==1),after[0]-before[0],before[1]-after[1],
             (before[1]-after[1])*(1-hp),max(-1.,min(1.,before[2]-after[2])),
             before[0]*cd*float(a in DIR),after[0]*(1.-cd)*float(a in DIR)]
        for i in (0,{73:1,74:2,4:3}[u[0]]):
            for j,v in enumerate(row):parts[i][j]+=v
    joint=[0.]*5
    for e,ds in hits.items():
        amt=sum(ds);life=vs[e][2]+vs[e][3]
        joint[0]+=min(amt,life)/24.
        joint[1]+=min(1.,amt/max(1,life))**2
        joint[2]+=max(0.,amt-life)/24.
        joint[3]+=max(0,len(ds)-1)
        joint[4]+=float(amt>3)
    core=parts[0]+joint
    return core+parts[1]+parts[2]+parts[3]+[v*float(len(us)<=3) for v in core]+[v*float(len(vs)<=2) for v in core]
