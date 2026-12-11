"""Freeze discrete opening choices and a local combat allocator that values simultaneous firing."""
from candidate import *
from coord import Policy as Pursuit
CFG={
 'far':dict(anchor='rear',guard=0,evade=0),
 'barrier':dict(anchor='rear',guard=1,evade=0),
 'together':dict(anchor='ally',guard=1,evade=1),
 'ring':dict(anchor='corner',guard=1,evade=1),
 'sweep':dict(anchor='corner',guard=0,evade=0),
 'hydra':dict(anchor='rear',guard=1,evade=1,prior=1),
 'frontal':dict(anchor='hold',guard=0,evade=0),
}
def margin(p,v):return dist(p,xy(v))-(5.8 if typ(v)==HYDRA else 1)
class Policy:
    needs_base=False
    def __init__(self,arm):
        self.c=CFG[arm];self.age=0;self.phase='gather';self.anchor=None;self.targets={};self.prev={};self.motion={};self.assigned={};self.last_foes={};self.oldhp={}
    def act(self,s,_):
        self.age+=1
        live={a:u for a,u in s['allies'].items() if u['alive']};foes=s['visible_enemies']
        ans=[0]*5;labels={}
        if not live:return ans,labels
        if self.anchor is None:
            pos=[xy(u) for u in live.values()];cent=center(pos);self.spread=max(dist(x,y) for x in pos for y in pos)>7
            if self.c['anchor']=='corner':
                self.anchor=min(([3,3],[3,29],[29,3],[29,29]),key=lambda p:sum(dist(p,q) for q in pos))
            elif self.c['anchor']=='rear':
                self.anchor=vector(cent,[16,16],-7) if self.spread else cent
            elif self.c['anchor']=='ally':
                self.anchor=min(pos,key=lambda q:sum(dist(x,q) for x in pos)-3*dist(q,[16,16]))
            else:self.anchor=cent
            self.anchor=[max(2,min(30,v)) for v in self.anchor]
        ds=[dist(xy(u),self.anchor) for u in live.values()]
        if self.phase=='gather' and (max(ds)<3.4 or self.age>24 or len(live)<=2 or self.c['anchor']=='hold'):
            self.phase='defend'
        Pursuit.targets_now(self,live,foes);cent=center([xy(u) for u in live.values()])
        if self.phase=='defend' and self.age>30 and not foes:self.phase='search'
        reserves={e:0 for e in foes}
        for a in sorted(live,key=lambda a:(typ(live[a])!=HYDRA,a)):
            u=live[a];kind=typ(u);pos=xy(u);rel=s['relations'][a];idx=index(a);cd=u['weapon_cooldown_loops']
            kill=[e for e,r in rel.items() if r['smac_attack_available']];shoot=[e for e in kill if rel[e]['in_weapon_range'] is True or kind==BANE and rel[e]['distance']<1.2]
            def sus(e):
                v=foes[e];d=dist(pos,xy(v)); near=[b for b,vv in live.items() if dist(xy(vv),xy(v))<(6 if typ(vv)==HYDRA else 2.5)]
                if kind==BANE:
                    return -.85*d+2.7*sum(dist(xy(w),xy(v))<2.2 for w in foes.values())+1.8*any(typ(live[b])==LING for b in near)+1.2*(typ(v)==HYDRA)
                return 1.15*len(near) - .85*d - .065*v['health'] - 8*(reserves[e]>=v['health'])+ (3.5 if kind==HYDRA else -2.8)*(typ(v)==BANE)+self.c.get('prior',0)*6*(typ(v)==HYDRA)+.65*(e==self.assigned.get(a))
            threats=[e for e,f in foes.items() if self.targets.get(e)==a and margin(pos,f)<2.2]; blast=[e for e,f in foes.items() if typ(f)==BANE and dist(pos,xy(f))<=3.7]
            force_gather=self.phase=='gather' and dist(pos,self.anchor)>1.8 and len([d for d in ds if d>3.4])>=1
            can_hold=any(rel[e]['in_weapon_range'] is True for e in foes)
            danger=sum(12 if typ(foes[e])==HYDRA else 6 for e in threats)
            skirm=self.c['evade'] and len(live)>1 and kind!=BANE and ((danger>=u['health']*.52 and len(threats)>0) or (kind==LING and blast))
            if skirm:
                pursuers=blast or threats
                def score(q):return min(margin(q,foes[e]) for e in pursuers)-.19*dist(q,cent)+.20*min(4,q[0],32-q[0],q[1],32-q[1])
                opts=[(score(q),m) for m,q in dirs(s,a).items()]
                if opts and max(opts)[0]>score(pos)+.12:
                    ans[idx]=max(opts)[1];labels[a]='escape';continue
            if force_gather and not (self.c['guard'] and shoot and cd<8 and (kind==HYDRA or kind==BANE)):
                ans[idx]=toward(s,a,self.anchor);labels[a]='gather';continue
            if kill:
                e=max(kill,key=sus);self.assigned[a]=e; ans[idx]=attack(e);labels[a]='attack_'+e
                if cd<=8:reserves[e]+=12 if kind==HYDRA else 35 if kind==BANE else 5
                continue
            # Standing acquires targets in native range even when masked, and lets nearby enemies close.
            if can_hold or self.phase=='defend' and (not foes or self.age<24) and dist(pos,self.anchor)<2.9:
                ans[idx]=1;labels[a]='hold';continue
            if self.phase=='gather':dest=self.anchor
            elif foes:
                e=max(foes,key=sus);dest=xy(foes[e])
            else:dest=s['search_location']
            ans[idx]=toward(s,a,dest);labels[a]='rendezvous' if self.phase=='gather' else 'advance'
        return ans,labels
