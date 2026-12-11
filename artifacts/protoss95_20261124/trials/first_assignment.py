"""At the first playable beat, split expected enemy locks across supported Protoss units."""
import itertools, math
from collections import Counter
from decision import child
DIRECTIONS={2:(0,1),3:(0,-1),4:(1,0),5:(-1,0)}
SPEED={4:1.125,73:1.125,74:1.477}
FIRE={4:7.,73:.1,74:6.}
DIST=math.dist
def domain(units,enemies):
    if len(units)!=5 or len(enemies)<3 or sum(u[0]==74 for u in units.values())<2:return False
    diameter=max(DIST(a[1],b[1]) for a in units.values() for b in units.values())
    return diameter<8
def compact(s):
    def pack(v):return [v['unit_type_id'],v['position'],v['health'],v['shield'],v.get('weapon_cooldown_loops') or 0.,v['radius']]
    return ({k:pack(v) for k,v in s['allies'].items() if v['alive']},{k:pack(v) for k,v in s['visible_enemies'].items()})
def reach(a,b):return FIRE[a[0]]+a[5]+b[5]
def alpha(k):return min(1.,max(0.,k))
def predict(us,vs,cmds,delta):
    pos={}
    for a,u in us.items():
        cmd=cmds[int(a[1:])];p=u[1];d=SPEED[u[0]]*delta
        if cmd in DIRECTIONS:
            dx,dy=DIRECTIONS[cmd];pos[a]=[p[0]+dx*d,p[1]+dy*d]
        elif cmd>=6 and (e:=vs.get('e'+str(cmd-6))) is not None:
            gap=DIST(p,e[1])-reach(u,e);z=DIST(p,e[1])
            t=min(d,max(0,gap))/max(.01,z);pos[a]=[p[i]+t*(e[1][i]-p[i]) for i in (0,1)]
        else:pos[a]=list(p)
    for _ in range(2):
        for a,b in itertools.combinations(us,2):
            p=pos[a];q=pos[b];r=us[a][5]+us[b][5];x=p[0]-q[0];y=p[1]-q[1];l=math.hypot(x,y)
            if .001<l<r:
                z=.47*(r-l)/l;p[0]+=x*z;p[1]+=y*z;q[0]-=x*z;q[1]-=y*z
    return pos
def evaluate(us,vs,cmds,delta,mode):
    pos=predict(us,vs,cmds,delta);load={a:0. for a in us};support=0.;angles=0.
    for e,v in vs.items():
        ds={a:DIST(p,v[1]) for a,p in pos.items()};near=min(ds.values())
        weights={a:math.exp(-min(10.,(d-near)/.52)) for a,d in ds.items()};norm=sum(weights.values())
        for a,w in weights.items():
            w/=norm;u=us[a];power=.92 if v[0]==73 else 1.20 if u[0]!=73 else .95
            load[a]+=w*power
            helpers=sum(alpha(1.-max(0.,ds[b]-reach(us[b],v))/3.) for b in us if b!=a)
            support+=w*min(2.,helpers)
    concentration=sum(v*v for v in load.values())+.8*max(load.values())
    release=0.
    for a,u in us.items():
        rc=cmds[int(a[1:])];distances=[DIST(pos[a],v[1])-reach(u,v) for v in vs.values()]
        ready=u[4]<=8;release+=alpha(1.-max(0.,min(distances))/2)
        if rc>=6 and 'e'+str(rc-6) in vs:release+=.5*alpha(1.-max(0.,DIST(pos[a],vs['e'+str(rc-6)][1])-reach(u,vs['e'+str(rc-6)])))
        if rc in DIRECTIONS and ready and min(DIST(u[1],v[1])-reach(u,v) for v in vs.values())<=.01: release-=.8
    if mode=='acquire_cover':return -.70*concentration+1.15*support+1.25*release,load
    return -concentration+.45*support+.62*release,load
class TeamPolicy:
    def __init__(self,variant):self.base=child('shot_history_safe');self.mode=variant;self.started=False;self.telemetry={}
    def act(self,payload,actions):
        out=self.base.act(payload,actions);self.telemetry=self.base.telemetry
        if self.started:return out
        self.started=True;s=payload['state'];us,vs=compact(s)
        if not domain(us,vs):return out
        score0,prior=evaluate(us,vs,out,.80,self.mode)
        if max(prior.values())<1.75:return out
        scores0=[evaluate(us,vs,out,q,self.mode)[0] for q in (.63,1.)]
        options={a:[int(c) for c in s['movement_candidates'][a] if int(c)!=out[int(a[1:])]] for a in us}
        best=.25 if self.mode=='acquire_once' else .45;chosen=out;expected=prior
        for size in (1,2):
            if size>1 and self.mode=='acquire_once':continue
            for actors in itertools.combinations(us,size):
                for moves in itertools.product(*(options[a] for a in actors)):
                    proposed=list(out)
                    for a,c in zip(actors,moves):proposed[int(a[1:])]=c
                    one,load=evaluate(us,vs,proposed,.80,self.mode);delta=one-score0-.15*size
                    if delta<=best:continue
                    ends=[evaluate(us,vs,proposed,q,self.mode)[0]-s0 for q,s0 in zip((.63,1.),scores0)]
                    if min(ends)<.1:continue
                    adjusted=.5*delta+.5*min(ends)-.11*size
                    if adjusted>best:best=adjusted;chosen=proposed;expected=load
        self.telemetry={'mode':self.mode,'opening_contact':True,'expected_load_before':prior,'expected_load_after':expected,'changed':[i for i in range(5) if out[i]!=chosen[i]],'margin':round(best,3)}
        return chosen
