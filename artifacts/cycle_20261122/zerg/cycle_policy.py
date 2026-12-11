from math import dist, hypot, exp, ceil
from itertools import combinations,product
from candidate import *
from forecast import Policy as Old
from coord import Policy as Pursuit
SPEED={LING:1.475,HYDRA:1.125,BANE:1.25}
RADIUS={LING:1.,HYDRA:5.88,BANE:1.075}
DAMAGE={LING:5,HYDRA:12,BANE:35}
MODES={'pods':('pods','balanced'),'claw':('raid','kill_ranged'),'screen':('pods','screen'),'pin':('wave','kill_ranged'),'river':('line','screen'),'guardpost':('posts','balanced'),'coast':('posts','kill_ranged'),'rush':('raid','tempo'),'rotate':('line','rotate'),'anvil':('wave','screen'),'defense':('wall','balanced'),'hunt':('pods','tempo')}
def make(name):
    if name=='formal_r3':
        from frozen.r3 import controller
        from pathlib import Path
        import json
        return controller(json.loads((Path(__file__).resolve().parent/'freeze_third.json').read_text())['selected'])
    if name=='formal_r2':
        from frozen.r2 import controller
        from pathlib import Path
        import json
        name=json.loads((Path(__file__).resolve().parent/'freeze_second.json').read_text())['selected'];return controller(name)
    if name=='formal_r1':
        from frozen.r1.policy import Salvo
        return Salvo('salvo_edge_17')
    if name=='joint_focus':
        import sys
        from pathlib import Path
        sys.path.insert(0,str(Path(__file__).resolve().parent.parent/'swarm'))
        from swarm_policy import Controller
        return Controller(name)
    if name in MODES:return Deployment(name)
    if name.startswith('tier_'):
        from dispatch import Router
        actor=Old('forecast');inner=Deployment(name[5:]);inner.base=Router('tree1');actor.base=inner;return actor
    if name.startswith('salvo_'):
        from salvo import Salvo
        return Salvo(name)
    if name.startswith('relay_'):
        from rendezvous import Rendezvous
        return Rendezvous(name)
    if name.startswith('critic_'):
        from team_value import Critic
        return Critic(name)
    if name.startswith('impact_'):
        from detonation import Impact
        return Impact(name)
    if name.startswith('macro_'):
        from macros import BoundSkill
        return BoundSkill(name)
    if name.startswith('gate_'):
        from macro_gate import Gate
        return Gate(name)
    if name.startswith('corridor_'):
        from corridor import Corridor
        return Corridor(name)
    if name.startswith('lock_'):
        from locking import ReleaseGate
        return ReleaseGate(name)
    if name.startswith('pulse_'):
        from volley_pulse import Pulse
        return Pulse(name)
    if name.startswith('march_'):
        from march import March
        return March(name)
    if name.startswith('finish_'):
        from finish import Finisher
        return Finisher(name)
    if name.startswith('edgecommit_'):
        from edgecommit import EdgeCommit
        return EdgeCommit(name)
    if name.startswith('local_'):
        from hands import Hands
        return Hands(name)
    if name.startswith(('trained_','clean_')):
        from fitted import Choice
        return Choice(name)
    if name.startswith('comb_'):
        from compose import Combined
        return Combined(name)
    if name.startswith('graph_'):
        from graph import GraphPolicy
        return GraphPolicy(name)
    if name.startswith('case_'):
        from cases import Cases
        return Cases(name)
    raise KeyError(name)
class Deployment:
    needs_base=False
    def __init__(self,name):
        self.name=name;self.open,self.bias=MODES[name];self.base=Old('forecast');self.age=0;self.pods=[];self.targets={};self.prev={};self.prevp={};self.old={};self.seen={};self.last_focus={};self.compact=None
    def setup(self,al):
        ids=list(al);ps=[xy(v) for v in al.values()];self.origin=center(ps);self.compact=max(dist(p,q) for p in ps for q in ps)<=6
        def penalty(ids):
            ps=[xy(al[a]) for a in ids];maxd=max(dist(p,q) for p in ps for q in ps)
            return maxd+.25*sum(dist(p,q) for p in ps for q in ps)/len(ps)+4*all(typ(al[a])!=HYDRA for a in ids)+3*all(typ(al[a])==HYDRA for a in ids)
        pool=[]
        for pair in combinations(ids,2):
            rest=tuple(a for a in ids if a not in pair);pool.append((penalty(pair)+penalty(rest),pair,rest))
        _,p,q=min(pool);self.pods=[p,q];self.side=1 if self.origin[0]<16 else -1
        if self.open=='posts':
            # Each unit rallies *to* one of the two nearest actual fighting groups.
            self.posts=[center([xy(al[a]) for a in g]) for g in self.pods]
        else:
            self.posts=[self.origin,self.origin]
    def act(self,s,unused):
        baseline,old=self.base.act(s,None);self.age+=1
        al={a:v for a,v in s['allies'].items() if v['alive']};en=s['visible_enemies'];ps=[xy(v) for v in al.values()];cen=center(ps);r=s['relations']
        if self.compact is None:self.setup(al)
        Pursuit.targets_now(self,al,en)
        if self.age>38 or len(al)<3:return baseline,old
        actions=baseline.copy();tags={};res={e:0 for e in en};nearestpt=None
        if en:nearestpt=min((xy(v) for v in en.values()),key=lambda p:dist(p,cen))
        if self.open in ('pods','posts'):groups=[[a for a in p if a in al] for p in self.pods]
        else:groups=[list(al)]
        for j,group in enumerate(groups):
            if not group:continue
            gc=center([xy(al[a]) for a in group]);hs=[a for a in group if typ(al[a])==HYDRA];gs=[a for a in group if typ(al[a])!=HYDRA];opponents=list(en)
            if en:
                def rate(e):
                    v=en[e];p=xy(v);arr=sorted(max(0,r[a][e]['distance']-RADIUS[typ(al[a])])/SPEED[typ(al[a])] for a in group)
                    n=sum(r[a][e]['distance']<=RADIUS[typ(al[a])]+2 for a in group)
                    packed=sum(dist(p,xy(w))<4.8 for f,w in en.items() if e!=f)
                    priority=(3.6 if self.bias=='kill_ranged' else 1.65)*(typ(v)==HYDRA)-1.0*(typ(v)==BANE and not hs)
                    return .67*arr[0]+.55*arr[min(1,len(arr)-1)]+.15*arr[-1]+v['health']/(13+7*n)+.25*packed-priority-.85*(self.last_focus.get(j)==e)
                e=min(en,key=rate);self.last_focus[j]=e;ep=xy(en[e]);self.seen[j]=ep
            else:e=None;ep=self.seen.get(j,[max(2,min(30,gc[0]+self.side*5)),gc[1]])
            riskactors={a:[f for f in en if self.targets.get(f)==a and r[a][f]['distance']<RADIUS[typ(en[f])]+2.8] for a in group}
            for a in sorted(group,key=lambda b:(typ(al[b])==BANE,typ(al[b])==LING,b)):
                u=al[a];p=xy(u);k=typ(u);i=index(a);cd=u['weapon_cooldown_loops'];opts=dirs(s,a);rr=r[a];legal=[f for f in en if rr[f]['smac_attack_available']]
                if not en:
                    if self.compact:
                        if self.open in ('pods','posts','line','wall'):goal=self.origin
                        else:goal=vector(gc,[16+self.side*6,16],2)
                    elif self.open in ('pods','posts'):
                        anchor=self.posts[j] if self.open=='posts' else gc
                        goal=vector(anchor,[16,anchor[1]],1.5) if k==LING else anchor
                    elif self.open=='raid':goal=[16.0,min(29,max(3,self.origin[1]))]
                    else:goal=vector(self.origin,[16,16],-2) if self.open=='wall' else self.origin
                    actions[i]=toward(s,a,goal);tags[a]='form';continue
                def rank(f):
                    w=en[f];d=rr[f]['distance'];n=sum(r[b][f]['smac_attack_available'] for b in group);near=sum(dist(xy(g),xy(w))<2.2 for g in en.values())
                    if k==BANE:return d-2.45*near-2.5*(typ(w)==HYDRA)+1.2*(typ(w)==BANE)
                    return d*.48+w['health']/(16+7*n)+5*(res[f]>=w['health'])-2.7*(e==f)-(2.3 if self.bias=='kill_ranged' else .7)*(k==LING and typ(w)==HYDRA)-3.6*(k==HYDRA and typ(w)==BANE)
                shield=[f for f in en if typ(en[f])==BANE and rr[f]['distance']<3.8]
                if shield and k!=BANE and self.bias in ('rotate','screen') and any(b!=a and dist(p,xy(al[b]))<2.6 for b in al):
                    if k==LING or cd>=6:
                        def val(q):return min(dist(q,xy(en[f])) for f in shield)+.65*min(dist(q,xy(al[b])) for b in al if b!=a)
                        z=max(((val(q),h) for h,q in opts.items()),default=None)
                        if z and z[0]>val(p)+.2:actions[i]=z[1];tags[a]='peel';continue
                if legal:
                    f=min(legal,key=rank)
                    if k!=LING or rr[f]['in_weapon_range'] is True or e==f or self.bias!='kill_ranged' or rr[e]['distance']>4.9:
                        actions[i]=attack(f);res[f]+=DAMAGE[k]*(cd<=8);tags[a]='shot';continue
                if k==HYDRA and any(rr[f]['in_weapon_range'] is True for f in en):actions[i]=1;tags[a]='auto';continue
                if self.open=='wall' and len(en)<3 and self.age<12 and min(rr[f]['distance'] for f in en)>6.7:
                    goal=self.origin
                elif self.open in ('pods','posts') and len(al)>2 and not self.compact and self.age<20:
                    eta=sorted(max(0,r[b][e]['distance']-RADIUS[typ(al[b])])/SPEED[typ(al[b])] for b in group)
                    if len(eta)>=2 and eta[1]-eta[0]>3.5 and k==HYDRA:goal=vector(gc,ep,-1)
                    elif self.open=='posts' and dist(p,self.posts[j])>4.6 and dist(p,ep)>8:goal=self.posts[j]
                    else:goal=ep
                elif self.open=='line' and k==LING and hs and all(dist(ep,xy(al[b]))>7 for b in hs):goal=center([xy(al[b]) for b in hs])
                elif self.open=='wave' and k==LING and hs and all(dist(ep,xy(al[b]))>7.5 for b in hs):goal=vector(center([xy(al[b]) for b in hs]),ep,2)
                else:goal=ep
                if self.open=='raid' and k==LING and len(opponents)>=2 and typ(en[e])==HYDRA and rr[e]['distance']>3.2:
                    dx=ep[0]-gc[0];dy=ep[1]-gc[1];dn=max(.2,hypot(dx,dy));sign=1 if (p[1]-gc[1])*dx-(p[0]-gc[0])*dy>0 else -1
                    goal=[ep[0]-sign*1.3*dy/dn,ep[1]+sign*1.3*dx/dn]
                actions[i]=toward(s,a,goal);tags[a]='close'
        return actions,dict(tactical=self.name,groups=self.pods,actions=tags)
