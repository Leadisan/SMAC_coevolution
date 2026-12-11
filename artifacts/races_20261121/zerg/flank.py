"""Choose a common visible enemy wing, stage at a rear bank before combat on dispersed spawns."""
import math
from candidate import *
from itertools import combinations
CFG={
    'wing1':(1,4,0,1), 'wing2':(1,8,0,1), 'wing3':(1,12,0,2), 'wing4':(2,8,1,2),
    'circle':(3,9,0,1), 'splitwing':(2,6,0,0),
    'darts':(1,8,2,2),'shy':(1,12,1,1)
}
class Policy:
    needs_base=False
    def __init__(self,arm):
        self.open,self.depth,self.dodge,self.fire=CFG[arm];self.age=0;self.anchor=None;self.target=None;self.lastpos=None;self.on_combat=False
        self.last_actor={};self.next={};self.aim_steps=0
    def act(self,s,_):
        self.age+=1;live={a:u for a,u in s['allies'].items() if u['alive']};foes=s['visible_enemies']
        ans=[0]*5;mode={}
        if not live:return ans,mode
        ps=[xy(u) for u in live.values()];cen=center(ps)
        if self.anchor is None:
            self.spread=max(dist(x,y) for x in ps for y in ps)>7; self.start=cen
            if self.spread:
                # Try rear edge, or form beside a real sub-group on the nearer flank.
                v=vector(cen,[16,16],-self.depth)
                if self.open==2:
                    q=min(ps,key=lambda q:sum(sorted(dist(q,x) for x in ps)[:4])+ .75*dist(q,v))
                    v=[v[0],q[1]]
                self.anchor=[max(1.5,min(30.5,x)) for x in v]
            else:self.anchor=[max(2,min(30,cen[0]+self.depth)),cen[1]]
        if foes:
            def priority(e):
                f=foes[e];q=xy(f)
                support=sum(math.exp(-dist(q,xy(v))/4) for v in foes.values() if v!=f)
                own_d=sorted(dist(q,x) for x in ps)
                return .42*own_d[0]+.5*own_d[min(2,len(ps)-1)]+1.6*support+.016*f['health']-.9*(e==self.target)-1.3*(typ(f)==BANE)
            self.target=min(foes,key=priority);self.lastpos=xy(foes[self.target])
        if not self.on_combat:
            radii=sorted(dist(self.anchor,q) for q in ps)
            if self.spread:
                arranged=sum(d<4.8 for d in radii)>=max(2,len(live)-1)
                if arranged or self.age>=25:self.on_combat=True
            elif self.age>2 and foes:self.on_combat=True
        goal=self.lastpos if self.on_combat and self.lastpos else self.anchor
        reserves={e:0 for e in foes};used={}
        for a in sorted(live,key=lambda a:(typ(live[a])!=HYDRA,a)):
            u=live[a];pos=xy(u);idx=index(a);kind=typ(u);r=s['relations'][a];cd=u['weapon_cooldown_loops']
            legal=[e for e in foes if r[e]['smac_attack_available']];near=min((r[e]['distance'] for e in foes),default=100)
            physical=[e for e in legal if r[e]['in_weapon_range'] is True or kind==BANE]
            def select(e):
                f=foes[e];d=r[e]['distance'];q=xy(f);hp=f['health'];k=typ(f)
                count=sum(dist(q,xy(g))<2.2 for g in foes.values())
                if kind==BANE:
                    held=any(typ(v)==LING and dist(xy(v),q)<2 for v in live.values())
                    return d-2.5*count-1.5*held+1*(k==BANE)
                avail=sum(s['relations'][b][e]['smac_attack_available'] for b in live)
                return .6*d+.11*hp+self.fire*(-1.8*(e==self.target) -1.2*avail)+5.5*(reserves[e]>=hp)-2*(kind==HYDRA and k==BANE)+2*(kind==LING and k==BANE)
            basis='wing'
            ownback=dist(pos,self.anchor)
            blast=[v for v in foes.values() if typ(v)==BANE and dist(pos,xy(v))<2.8]
            if self.dodge and kind!=BANE and blast and not (kind==HYDRA and cd<=8 and legal):
                options=[(min(dist(q,xy(v)) for v in blast)-.08*dist(q,goal),act) for act,q in dirs(s,a).items()]
                if options:ans[idx]=max(options)[1];mode[a]='disperse';continue
            if self.dodge==2 and kind==HYDRA and cd>8 and any(typ(v)==LING and dist(pos,xy(v))<2.7 for v in foes.values()):
                options=[(min(dist(q,xy(v)) for v in foes.values())-.13*dist(q,cen),act) for act,q in dirs(s,a).items()]
                if options:ans[idx]=max(options)[1];mode[a]='kite';continue
            if legal and (self.on_combat or ownback<3.8 or self.fire and (kind==HYDRA and cd<=8 and physical or kind==BANE)):
                e=min(legal,key=select);act=attack(e);reserves[e]+=(12 if kind==HYDRA else 35 if kind==BANE else 5) if cd<=8 else 0
                ans[idx]=act;mode[a]='volley_'+e;continue
            if self.on_combat and kind==HYDRA and any(r[e]['in_weapon_range'] is True for e in foes):
                ans[idx]=1;mode[a]='edge';continue
            options=dirs(s,a)
            def progress(q):
                crowd=sum(max(0,1.4-dist(q,k)) for k in used.values())
                anchor_dist=dist(q,goal)
                if not self.on_combat:return anchor_dist+.7*crowd
                penalty=(max(dist(q,cen)-5,0)*.8 if kind==HYDRA else 0)
                return anchor_dist+.9*crowd+penalty
            z=min(((progress(q),act,q) for act,q in options.items()),default=None)
            if z and z[0]<progress(pos)-.04:
                ans[idx]=z[1];used[a]=z[2]
            else:ans[idx]=1;used[a]=pos
            mode[a]='rear_stage' if not self.on_combat else basis
        return ans,mode
