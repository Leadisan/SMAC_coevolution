"""A mobile rendezvous: the reserve comes to the exposed flank while the flank returns fire."""
from pathlib import Path
from itertools import combinations
import math,sys
HERE=Path(__file__).resolve().parent
ROOT=HERE.parents[2]
sys.path.insert(0,str(ROOT/'artifacts/races_20261121/specialist'))
from giant_cover_switch import TeamPolicy as Incumbent
from micro import Track,idx,reach
from current.skills.movement_scoring import predicted_move

def dist(u,v):return math.dist(u,v)
def pos(u):return u['position']
def hp(u):return u['health']+u['shield']
def legal(s,a,e):return s['relations'][a][e]['smac_attack_available']
def step_move(s,a,target,foes,allies,avoid):
    origin=pos(allies[a])
    def cost(p):
        threat=sum(max(0.,1.7-(dist(p,pos(v))-reach(v,allies[a]))) for v in foes.values())
        crowd=sum(max(0.,.55-dist(p,pos(v))) for b,v in allies.items() if a!=b)
        return dist(p,target)+avoid*threat+.35*crowd
    opts=[(cost(origin),1),*((cost(predicted_move(s,a,int(j))['destination']),int(j)) for j in s['movement_candidates'][a])]
    return min(opts)[1]
def towards(p,q,length):
    d=dist(p,q)
    if d<1e-5:return q
    t=min(1,length/d);return [x+t*(y-x) for x,y in zip(p,q)]
class TeamPolicy:
    def __init__(self,variant):
        self.base=Incumbent('giant_cover_switch');self.variant=variant;self.active=None
        self.flank=None;self.threat=None;self.rally=None;self.step=0;self.telemetry={}
    def act(self,payload,base_actions):
        self.step+=1;s=payload['state'];live={a:u for a,u in s['allies'].items() if u['alive']};foes=s['visible_enemies']
        old=self.base.act(payload,base_actions);out=old.copy()
        if self.active is None:
            self.active=max((dist(pos(x),pos(y)) for x,y in combinations(live.values(),2)),default=0)>9
        if not self.active or self.step>18 or len(live)<5:return old
        if not foes:return old
        if self.flank is None:
            choices=[]
            for a,u in live.items():
                isolated=min(dist(pos(u),pos(v)) for b,v in live.items() if a!=b)
                e=min(foes,key=lambda k:dist(pos(u),pos(foes[k]))-reach(foes[k],u))
                pressure=reach(foes[e],u)-dist(pos(u),pos(foes[e]))
                if isolated<4 or pressure<-5:continue
                # Prefer an isolated fighter already under fire, not simply the nearest to map centre.
                score=isolated+.85*pressure+2*(u['unit_type_id']!=73)
                choices.append((score,a,e))
            if not choices:return old
            _,self.flank,self.threat=max(choices)
            hero=live[self.flank];p=pos(hero);foe=pos(foes[self.threat])
            options=[]
            for k in range(5):
                for j in range(16):
                    radius=1.9*k;angle=math.pi*j/8
                    q=[max(1.,min(31.,p[0]+radius*math.cos(angle))),max(1.,min(31.,p[1]+radius*math.sin(angle)))]
                    waits=sorted(max(0,dist(q,pos(u))-(5 if u['unit_type_id']!=73 else 1.2)) for b,u in live.items() if b!=self.flank)
                    return_time=dist(q,p)/1.35
                    danger=sum(max(0.,reach(v,hero)+1.5-dist(q,pos(v))) for v in foes.values())
                    cost=max(return_time,.5*(waits[0]+waits[1]))+.16*waits[2]+.35*danger+.12*return_time
                    options.append((cost,q))
            self.rally=min(options,key=lambda q:q[0])[1]
        a=self.flank;u=live[a];foe=foes.get(self.threat)
        if not foe:
            self.active=False;return old
        firing=[b for b,v in live.items() if b!=a and (dist(pos(v),pos(foe))<=reach(v,foe)+.3)]
        if len(firing)>=2 and self.step>3:
            self.active=False;return old
        for b,v in live.items():
            actual=[e for e,w in foes.items() if dist(pos(v),pos(w))<=reach(v,w)+.02 and legal(s,b,e)]
            cd=v['weapon_cooldown_loops']
            if cd<=7 and actual:
                e=self.threat if self.threat in actual else min(actual,key=lambda e:hp(foes[e]))
                out[idx(b)]=6+idx(e);continue
            if b==a:
                if self.variant=='meet_fire' and cd<=7 and v['unit_type_id']!=73 and dist(pos(v),pos(foe))<=reach(v,foe)+.15:
                    out[idx(b)]=1;continue
                target=self.rally
                if self.variant=='meet_fire' and dist(pos(v),target)<=2 and dist(pos(v),pos(foe))<=reach(foe,v)+1:
                    backup=min((w for k,w in live.items() if k!=a),key=lambda w:dist(pos(w),pos(v)))
                    target=pos(backup)
                out[idx(b)]=step_move(s,b,target,foes,live,.30)
            else:
                target=self.rally
                if self.variant=='meet_fire':
                    target=towards(pos(foe),self.rally,max(.8,reach(v,foe)-.8))
                if dist(pos(v),target)>1.1:out[idx(b)]=step_move(s,b,target,foes,live,.05)
        self.telemetry={'flank':self.flank,'threat':self.threat,'point':self.rally,'changes':[i for i,(v,w) in enumerate(zip(old,out)) if v!=w]}
        return out
