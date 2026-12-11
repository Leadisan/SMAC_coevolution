"""Alternative first-contact plans and a one-actor sustained draw through allied fire."""
import math
from pathlib import Path
import sys

HERE=Path(__file__).resolve().parent
ROOT=HERE.parents[2]
sys.path.insert(0,str(ROOT/"artifacts/races_20261121/specialist"))
from giant_cover_switch import TeamPolicy as Incumbent
from micro import Track, reach, tools

def centre(points):
    return tuple(sum(p[i] for p in points)/len(points) for i in (0,1))

def viable(s,a,e):
    row=s["relations"][a][e]
    return row["in_weapon_range"] and row["smac_attack_available"]

def pressure(enemy,friend,position):
    gap=math.dist(position,enemy["position"])-reach(enemy,friend)
    return max(0.,min(2.,1-gap*.5))

def move(s,a,point):
    current=s['allies'][a]['position']
    opts=[(math.dist(q,point),int(k)) for k,q in tools.destinations(s,a)]
    return min([(math.dist(current,point)-.10,1),*opts])[1]

class TeamPolicy:
    def __init__(self,variant):
        self.original=Incumbent("giant_cover_switch")
        self.variant=variant
        self.track=Track()
        self.age=0
        self.anchor=None
        self.bound=None
        self.stop=False
        self.telemetry={}

    def act(self,payload,base):
        s=payload['state']
        old=self.original.act(payload,base)
        self.track.update(s)
        self.age+=1
        self.telemetry={'events':{}}
        own={a:u for a,u in s['allies'].items() if u['alive']}
        foes=s['visible_enemies']
        if self.variant=='pursuit_lap':
            return self.lap(s,own,foes,old)
        if len(own)<5 or self.age>24 or self.stop:
            return old
        if self.variant=='sweep_gate':
            return self.sweep(s,own,foes,old)
        return self.gate(s,own,foes,old)

    def gate(self,s,own,foes,old):
        if not self.anchor:
            points=[u['position'] for u in own.values()]
            c=centre(points)
            opts=[(x,y) for x in (4,9,16,23,28) for y in (4,9,16,23,28) if min(x,32-x,y,32-y)<=4]
            def cost(q):
                ally=sorted(math.dist(p,q) for p in points)
                enemy=sorted(math.dist(v['position'],q) for v in foes.values())
                cross=sum(max(0,8-d) for d in enemy)
                return .58*ally[-1]+.42*ally[2] + .80*cross +.13*math.dist(q,c)
            self.anchor=min(opts,key=cost)
        near=sum(math.dist(v['position'],self.anchor)<4.1 for v in own.values())
        if near>=4 or sum(sum(viable(s,a,e) for a in own)>=3 for e in foes):
            self.stop=True;return old
        out=old.copy()
        for a,u in own.items():
            i=int(a[1:]);ready=u['weapon_cooldown_loops']<=8
            legal=[e for e in foes if viable(s,a,e)]
            native=[e for e,r in s['relations'][a].items() if r['in_weapon_range']]
            if ready and legal:
                out[i]=6+int(min(legal,key=lambda e:(foes[e]['effective_health'],e))[1:])
            elif ready and native and u['unit_type_id']!=73:
                out[i]=1
            else:
                out[i]=move(s,a,self.anchor)
        self.telemetry={'anchor':self.anchor,'phase':'rim_gather','events':{a:[old[i],out[i]] for i in range(5) for a in [f'u{i}'] if old[i]!=out[i]}}
        return out

    def sweep(self,s,own,foes,old):
        if not foes:return old
        if self.bound and self.bound not in foes:
            self.stop=True; return old
        if not self.bound:
            def key(e):
                v=foes[e]
                our=sorted(max(0.,math.dist(u['position'],v['position'])-reach(u,v)) for u in own.values())
                peers=[math.dist(v['position'],w['position']) for f,w in foes.items() if f!=e]
                return .46*our[2]+.50*our[3] + .033*v['effective_health'] +sum(max(0,7-d) for d in peers)*.25 -1.5*(v['unit_type_id']==4)
            self.bound=min(foes,key=key)
        v=foes[self.bound];out=old.copy()
        for a,u in own.items():
            i=int(a[1:]);r=s['relations'][a][self.bound]
            if r['smac_attack_available']:out[i]=6+int(self.bound[1:]);continue
            if r['in_weapon_range'] and u['weapon_cooldown_loops']<=8:
                out[i]=1;continue
            alt=[e for e in foes if viable(s,a,e)]
            if alt and u['weapon_cooldown_loops']<=8:
                out[i]=6+int(min(alt,key=lambda e:foes[e]['effective_health'])[1:]);continue
            out[i]=move(s,a,v['position'])
        self.telemetry={'target':self.bound,'phase':'first_pick','events':{a:[old[i],out[i]] for i in range(5) for a in [f'u{i}'] if old[i]!=out[i]}}
        return out

    def lap(self,s,own,foes,old):
        options=[]
        for a,u in own.items():
            p=u['position'];i=int(a[1:])
            follows=[v for e,v in foes.items() if self.track.follow.get(e)==a and pressure(v,u,p)>0]
            if not follows:continue
            helpers=[c for b,c in own.items() if b!=a]
            if not helpers:continue
            if all(math.dist(c['position'],v['position'])>reach(c,v)+2 for v in follows for c in helpers):continue
            ready=u['weapon_cooldown_loops']<=6
            if ready and any(viable(s,a,e) and foes[e]['effective_health']<15 for e in foes):continue
            if (len(follows)==1 and u['unit_type_id']==73) or (ready and len(follows)==1 and all(v['unit_type_id']!=73 for v in follows)):continue
            def score(q):
                group=centre([w['position'] for w in helpers])
                risk=sum(pressure(v,u,q) for v in follows)
                friendly=min(math.dist(q,c['position']) for c in helpers)
                # Reward moving around the friendly formation without forcing the runner into a corner.
                space=min(q[0],q[1],32-q[0],32-q[1])
                return -2.9*risk-.19*max(0,friendly-5)-.75*max(0,2.4-space)-.04*math.dist(q,group)
            cand=[(score(q),k) for k,q in tools.destinations(s,a)]
            if not cand:continue
            val,k=max(cand)
            if val-score(p)>.21 and old[i]!=k:options.append((len(follows),val-score(p),a,k))
        if not options:return old
        _,_,a,cmd=max(options);out=old.copy();out[int(a[1:])]=cmd
        self.telemetry={'phase':'draw_through_fire','events':{a:[old[int(a[1:])],cmd]}}
        return out
