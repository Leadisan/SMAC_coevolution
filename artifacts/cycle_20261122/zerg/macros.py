"""Four-decision bounded joint skills for Zerg 5v5, with stable unit and enemy identities."""
from cycle_policy import *
from pathlib import Path
import json
NAMES=['release','duel','pair','guard','block','clamp']
def encode(s):
    aa={a:u for a,u in s['allies'].items() if u['alive']};ee=s['visible_enemies'];r=s['relations']
    def props(units):
        p=[xy(v) for v in units.values()]
        return [len(p),sum(typ(v)==HYDRA for v in units.values()),sum(typ(v)==BANE for v in units.values()),sum(v['health'] for v in units.values())/100,max((dist(x,y) for x in p for y in p),default=0)/10]
    return props(aa)+props(ee)+[sum(r[a][e]['smac_attack_available'] for a in aa for e in ee)/5,sum(r[a][e]['in_enemy_weapon_range'] is True for a in aa for e in ee)/5,min((r[a][e]['distance'] for a in aa for e in ee),default=20)/5,sum(v['weapon_cooldown_loops']<5 for v in aa.values())/5]
def bind(s,mode):
    aa={a:u for a,u in s['allies'].items() if u['alive']};ee=s['visible_enemies'];r=s['relations']
    if not aa or not ee:return None
    direct=lambda a,e:max(0,r[a][e]['distance']-RADIUS[typ(aa[a])])/SPEED[typ(aa[a])]
    danger=lambda a,e:max(0,r[a][e]['distance']-RADIUS[typ(ee[e])])/SPEED[typ(ee[e])]
    if mode=='release':
        choices=[(direct(a,e)-.5*(r[a][e]['in_weapon_range'] is True)+aa[a]['weapon_cooldown_loops']*.06+ee[e]['health']*.003,a,e) for a in aa if typ(aa[a])==HYDRA for e in ee if r[a][e]['distance']<7.7]
        if not choices:return None
        _,a,e=min(choices);return a,None,e
    if mode=='duel':
        choices=[(direct(a,e)+.1*danger(a,e)+.006*ee[e]['health']-.23*(typ(aa[a])==HYDRA),a,e) for a in aa if typ(aa[a])!=BANE for e in ee if r[a][e]['distance']<7.8]
        if not choices:return None
        _,a,e=min(choices);return a,None,e
    if mode in ('pair','clamp'):
        choices=[]
        for a,b in combinations(aa,2):
            for e in ee:
                da,db=direct(a,e),direct(b,e)
                if max(da,db)>4.5:continue
                choices.append((max(da,db)+ee[e]['health']/(DAMAGE[typ(aa[a])]+DAMAGE[typ(aa[b])])*.7+(.5 if typ(aa[a])==typ(aa[b])==BANE else 0),a,b,e))
        if not choices:return None
        _,a,b,e=min(choices);return a,b,e
    z=[]
    for a,u in aa.items():
        if typ(u)==BANE:continue
        for e,w in ee.items():
            if danger(a,e)>3.7:continue
            for b,v in aa.items():
                if b==a or direct(b,e)>4.0 or mode=='block' and typ(v)==HYDRA:continue
                d=r[a][e]['distance'];weight=(0.4+u['health']/u['max_health'])+.28*danger(a,e)+.27*direct(b,e)-.06*sum(r[a][f]['in_enemy_weapon_range'] is True for f in ee)-.25*(typ(v)==HYDRA)
                z.append((weight,a,b,e))
    if not z:return None
    _,a,b,e=min(z);return a,b,e
def perform(s,base,mode,roles,age):
    aa=s['allies'];ee=s['visible_enemies'];r=s['relations'];a,b,e=roles;out=base.copy()
    if not aa[a]['alive'] or b is not None and not aa[b]['alive'] or e not in ee:return out,False
    w=ee[e];ep=xy(w);u=aa[a];p=xy(u)
    def strike(x,flank=None):
        v=aa[x];k=typ(v);rr=r[x][e]
        if rr['smac_attack_available']:return attack(e)
        if k==HYDRA and rr['in_weapon_range'] is True:return 1
        if k==LING and rr['distance']<3.6:return 1
        return toward(s,x,flank or ep)
    if mode in ('release','duel'):
        if mode=='release' or u['weapon_cooldown_loops']<7:out[index(a)]=strike(a);return out,True
        opts=dirs(s,a);d=r[a][e]['distance'];kind=typ(u);rk=RADIUS[kind]
        def rank(q):
            close=dist(q,ep);foe=min(dist(q,xy(v))-RADIUS[typ(v)] for v in ee.values());return -.95*max(0,close-(rk+.4))+.48*min(3,foe)-(.65 if kind==LING else 1.2)*abs(close-(rk-.35))
        z=max(((rank(q),k) for k,q in opts.items()),default=None)
        out[index(a)]=z[1] if z and z[0]>rank(p)+.10 else strike(a);return out,True
    if mode in ('pair','clamp'):
        for x,y in ((a,b),(b,a)):
            offset=None
            if mode=='clamp' and typ(aa[x])==LING and r[x][e]['distance']>2.2 and typ(w)!=BANE:
                lateral=vector(ep,xy(aa[y]),-1.0);offset=lateral
            out[index(x)]=strike(x,offset)
        return out,True
    partner=aa[b];pp=xy(partner);d=r[a][e]['distance']
    if mode=='block':
        # Keep ranged shot while fast ally takes the crossing point nearest to the threatened unit.
        if r[a][e]['smac_attack_available'] or r[a][e]['in_weapon_range'] is True:out[index(a)]=strike(a)
        cut=vector(p,ep,min(d,1.7+.22*d));out[index(b)]=strike(b) if r[b][e]['smac_attack_available'] else toward(s,b,cut);return out,True
    if mode=='guard':
        out[index(b)]=strike(b)
        # Preserve the known ready finishing shot; one protected unit can step toward the helper.
        if not (u['weapon_cooldown_loops']<=5 and w['health']<=DAMAGE[typ(u)] and r[a][e]['smac_attack_available']):
            opts=dirs(s,a);score=lambda q:dist(q,ep)-.52*dist(q,pp)-.35*max(0,3-min(q[0],q[1],32-q[0],32-q[1]));z=max(((score(q),k) for k,q in opts.items()),default=None)
            if z and z[0]>score(p)+.08:out[index(a)]=z[1]
        return out,True
    return out,False
class BoundSkill:
    needs_base=False
    def __init__(self,name,base=None):
        self.mode=name.split('_')[1];self.base=base or Old('forecast');self.roles=None;self.life=0;self.pulse=0;self.t=0
    def act(self,s,old):
        base,log=self.base.act(s,None);self.t+=1
        if self.pulse:self.pulse-=1;return base,log
        if self.roles is None:
            self.roles=bind(s,self.mode)
            if self.roles is None:return base,log
            self.life=4
        out,valid=perform(s,base,self.mode,self.roles,4-self.life);rec=dict(macro=self.mode,roles=self.roles,life=self.life,previous=log);self.life-=1
        if not valid or self.life==0:self.roles=None;self.pulse=4
        return out,rec
