"""Compare concerted first contact with defending centre in a Protoss 5v5 game."""
import math
import sys
from pathlib import Path

HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(HERE))
import controller as glm
from micro import Track

def avg(units):
    return glm.avg([v['position'] for v in units])
def dist(u,v):
    return math.dist(u,v)
def speed(u):
    return {73:1.13,74:1.49,4:1.11}[u['unit_type_id']]
def width(units):
    return max((dist(a['position'],b['position']) for a in units for b in units),default=0)
def clip(p):
    return tuple(max(2.,min(30.,x)) for x in p)
def shots(u,v):
    return {73:15.,74:13. if v['unit_type_id']==73 else 18.,4:29. if v['unit_type_id']==73 else 19.}[u['unit_type_id']]
def near(s,a,v):
    u=s['allies'][a];return (dist(u['position'],v['position'])-glm.reach(u,v))/speed(u)

class TeamPolicy:
    def __init__(self,variant):
        self.variant=variant
        self.original=glm.giant_cover_switch.TeamPolicy('giant_cover_switch')
        self.track=Track()
        self.age=0
        self.active=True
        self.side=None
        self.anchor=None
        self.target=None
        self.clock=0
        self.last={}
        self.telemetry={}
        if variant not in ('break_contact','edge_post','hook_line'):raise ValueError(variant)
    def direction(self,us,foes):
        centre=avg(us)
        # Four compatible directions given the current information; rate each by our arrival ahead
        # of supporting enemy units, and avoid driving an isolated squad off the map.
        anchors=[]
        for dx,dy in ((-1,0),(1,0),(0,-1),(0,1)):
            far=clip((centre[0]+dx*8,centre[1]+dy*8))
            times=sorted(dist(far,v['position'])/speed(v) for v in foes.values())
            our=sorted(dist(far,v['position'])/speed(v) for v in us)
            spacing=(min(9.,times[1]-times[0]) if len(times)>1 else 0)
            score=spacing - .70*our[2] -.20*our[-1]
            if len(times)>2:score+=.25*min(12.,times[2])
            if self.variant=='break_contact' and times:score-=.5*times[0]
            if self.variant=='edge_post':score-=.65*min(*far,32-far[0],32-far[1])
            anchors.append((score,(dx,dy),far))
        _,self.side,self.anchor=max(anchors,key=lambda x:x[0])
    def opening(self,s,us,foes,cmd):
        if len(us)<4 or self.age>31:self.active=False
        if not self.active:return
        centre=avg(us.values())
        if self.anchor is None:self.direction(list(us.values()),foes)
        if self.target in foes and self.clock<6:
            self.clock+=1
        elif foes:
            def value(e):
                v=foes[e];arrival=sorted(max(0.,near(s,a,v)) for a in us)
                support=sorted(dist(x['position'],v['position'])/speed(x) for k,x in foes.items() if e!=k)
                return (arrival[1]+.32*arrival[2]+glm.hp(v)/95
                        -.34*min(12.,support[0] if support else 12.)+
                        .16*dist(v['position'],self.anchor))
            self.target=min(foes,key=value)
            self.clock=0
        if self.age>4 and self.target and self.target not in foes:
            self.active=False;return
        dest=self.anchor
        if self.target in foes and self.variant=='break_contact':dest=foes[self.target]['position']
        if self.age>12 and not foes and width(list(us.values()))<5:self.active=False;return
        for a,u in us.items():
            i=glm.index(a); legal=s['relations'][a]
            direct=[e for e in foes if glm.tools.legal_shot(s,a,e)]
            # Always permit an immediately available shot or an edge acquisition. Do not
            # erase the ready firing opportunity just to reach a geometrical waypoint.
            if u['weapon_cooldown_loops']<=8:
                if self.target in direct:
                    cmd[i]=glm.shot(self.target);continue
                if direct:continue
                if any(row['in_weapon_range'] for row in legal.values()) and u['unit_type_id']!=73:cmd[i]=1;continue
            if self.target in legal and legal[self.target]['smac_attack_available'] and u['unit_type_id']==73:
                cmd[i]=glm.shot(self.target);continue
            # Give ranged and melee a lateral slot relative to intended approach; ignore
            # the slot once targets are in reach so distant team-mates can keep closing.
            dx,dy=self.side
            shift=(i%3-1)*1.35
            advance=(1.0 if u['unit_type_id']==73 else -1.0) if not direct else 0
            point=clip((dest[0]+advance*dx-shift*dy,dest[1]+advance*dy+shift*dx))
            if self.variant=='edge_post' and direct and u['unit_type_id']!=73:
                continue
            if dist(u['position'],point)>1.5:
                cmd[i]=glm.toward(s,a,point,cmd[i])

    def hook(self,s,us,foes,cmd):
        if not foes or len(us)<2:return
        # An interpreter binds the front runner using the public estimate of who the
        # approaching enemies are following. Several pursuers may be healthy and far.
        def trailing(a):
            u=us[a]
            return [e for e,v in foes.items() if self.track.follow.get(e)==a and near(s,a,v)<7.]
        es={a:trailing(a) for a in us}
        valid=[a for a in us if len(es[a])>=2]
        if not valid:return
        a=max(valid,key=lambda k:(len(es[k]),k==self.target,speed(us[k]),-glm.fraction(us[k])))
        self.target=a
        u=us[a];point=u['position'];chasers=[foes[e] for e in es[a]]
        helpers=[(k,v) for k,v in us.items() if k!=a]
        e=min(es[a],key=lambda t:glm.hp(foes[t])/(1+sum(1.5 if glm.tools.legal_shot(s,k,t) else .3 for k,v in helpers)))
        low=any(glm.tools.legal_shot(s,a,t) and glm.hp(foes[t])<=shots(u,foes[t]) for t in es[a])
        if low and u['weapon_cooldown_loops']<=8:return
        if len(us)<=2 and not any(glm.tools.legal_shot(s,k,e) for k,v in helpers):return
        def score(pos):
            wall=min(*pos,32-pos[0],32-pos[1]);dst=sorted(dist(pos,f['position'])-glm.reach(f,u) for f in chasers)
            # Favor a path beyond the *friendly* firing line, so pursuit must cross
            # that line. Avoid running parallel to our partners away from the engagement.
            gaps=[]
            for k,v in helpers:
                f=foes[e]; delta=dist(v['position'],f['position'])-glm.reach(v,f)
                if delta<5:
                    fv=(pos[0]-f['position'][0],pos[1]-f['position'][1])
                    length=max(.01,math.hypot(*fv));q=(f['position'][0]+2.5*fv[0]/length,f['position'][1]+2.5*fv[1]/length)
                    gaps.append(max(0,dist(q,v['position'])-glm.reach(v,f)))
            return 1.3*min(5,dst[0])+.5*min(5,dst[1])+.55*min(3.5,wall)-.95*(min(gaps) if gaps else min(dist(pos,v['position']) for k,v in helpers)*.35)
        moves=[(score(q),act) for act,q in glm.tools.destinations(s,a)]
        if moves and max(moves)[0]>score(point)+.08:
            cmd[glm.index(a)]=max(moves)[1]
            for k,v in helpers:
                if glm.tools.legal_shot(s,k,e):
                    cmd[glm.index(k)]=glm.shot(e)
                elif not any(glm.tools.legal_shot(s,k,t) for t in foes):
                    cmd[glm.index(k)]=glm.toward(s,k,foes[e]['position'],cmd[glm.index(k)])
    def act(self,payload,base):
        s=payload['state'];old=self.original.act(payload,base);cmd=list(old)
        us={k:v for k,v in s['allies'].items() if v['alive']};foes=s['visible_enemies']
        self.age+=1;self.track.update(s)
        if self.variant=='hook_line':self.hook(s,us,foes,cmd)
        else:self.opening(s,us,foes,cmd)
        self.telemetry={'age':self.age,'variant':self.variant,'target':self.target,'anchor':self.anchor,'changed':[i for i,(a,b) in enumerate(zip(cmd,old)) if a!=b]}
        return cmd
