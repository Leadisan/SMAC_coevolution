"""Visible pursuit inference, range-edge native acquisition and local group attacks."""
import math
from candidate import *
CONFIG={
 'edge':dict(evade=0,corner=0,auto=1),
 'chase1':dict(evade=1,corner=0,auto=1),
 'chase2':dict(evade=2,corner=1,auto=1),
 'side':dict(evade=2,corner=1,auto=1,wing=1),
 'camp':dict(evade=0,corner=1,auto=1,wall=1),
 'native':dict(evade=0,corner=0,auto=2)
}

class Policy:
    needs_base=False
    def __init__(self,arm):
        self.cfg=CONFIG[arm];self.age=0;self.anchor=None;self.targets={};self.prev={};self.centre=None;self.direction={};self.log={}
    def targets_now(self,live,foes):
        for e,v in foes.items():
            if self.targets.get(e) not in live:
                self.targets[e]=min(live,key=lambda a:dist(xy(live[a]),xy(v)))
            here=xy(v);last=self.prev.get(e); self.prev[e]=here
            if not last or dist(here,last)<.35:continue
            vel=[here[i]-last[i] for i in (0,1)]
            def sim(a):
                vec=[xy(live[a])[i]-last[i] for i in (0,1)]
                return sum(x*y for x,y in zip(vel,vec))/(.001+hypot(*vel)*hypot(*vec))-.023*dist(last,xy(live[a]))
            other=max(live,key=sim)
            if sim(other)>sim(self.targets[e])+.52:self.targets[e]=other
    def act(self,s,_):
        self.age+=1;live={a:u for a,u in s['allies'].items() if u['alive']};foes=s['visible_enemies'];out=[0]*5;labels={}
        if not live:return out,labels
        if not self.anchor:
            ps=[xy(u) for u in live.values()];c=center(ps);self.centre=c
            self.spread=max(dist(x,y) for x in ps for y in ps)>7
            self.anchor=vector(c,[16,16],-6) if self.cfg['corner'] and self.spread else c
            self.anchor=[max(2,min(30,v)) for v in self.anchor]
        self.targets_now(live,foes);damage={e:0 for e in foes}
        targeted={a:[] for a in live}
        for e in foes:targeted[self.targets[e]].append(e)
        options={a:dirs(s,a) for a in live}
        def danger(a,e):
            kind=typ(foes[e]);r=s['relations'][a][e]['distance']
            return (8 if kind==LING else 12 if kind==HYDRA else 25)*max(0,1-max(0,r-(1 if kind!=HYDRA else 5))/6)
        rank=sorted(live,key=lambda a:-sum(danger(a,e) for e in targeted[a])/max(1,live[a]['health'])-.15*(typ(live[a])==LING))
        retreaters=set()
        if len(live)>1 and self.cfg['evade']:
            for a in rank:
                threats=targeted[a];u=live[a]
                if not threats or typ(u)==BANE:continue
                if min(dist(xy(foes[e]),xy(u)) for e in threats)>8.5:continue
                supp=any(s['relations'][b][e]['distance']< (7 if typ(live[b])==HYDRA else 4) for b in live if b!=a for e in threats)
                if not supp and self.age>15:continue
                if self.cfg['evade']==1 and u['health']>=.65*u['max_health'] and not any(typ(foes[e])==BANE for e in threats):continue
                if self.cfg['evade']==2 and len(foes)==1 and len(live)==2 and typ(u)==HYDRA and u['weapon_cooldown_loops']<=8 and typ(foes[threats[0]])==LING:continue
                retreaters.add(a)
                if len(retreaters)>=max(1,len(live)//2):break
        for a in sorted(live,key=lambda a:(typ(live[a])!=HYDRA,a)):
            u=live[a];kind=typ(u);r=s['relations'][a];pos=xy(u);idx=index(a)
            legal=[e for e in foes if r[e]['smac_attack_available']]
            close=min((r[e]['distance'] for e in foes),default=100)
            primary=None
            if a in retreaters:
                opp=targeted[a];helpers=[b for b in live if b not in retreaters]
                def escape_score(q):
                    clear=min(dist(q,xy(foes[e]))-(5 if typ(foes[e])==HYDRA else 1) for e in opp)
                    clearance=min(q[0],32-q[0],q[1],32-q[1])
                    reach=min((dist(q,xy(live[b])) for b in helpers),default=0)
                    return min(clear,5)+.3*min(clearance,3)-.26*max(reach-2,0)
                opts=[(escape_score(p)+.12*(action==self.direction.get(a)),action) for action,p in options[a].items()]
                if opts and max(opts)[0]>escape_score(pos)-.07:
                    act=max(opts)[1];out[idx]=act;self.direction[a]=act;labels[a]='draw';continue
            def target_score(e):
                f=foes[e];d=r[e]['distance'];eid=typ(f)
                peers=sum(dist(xy(v),xy(f))<2.45 for v in foes.values())
                if kind==BANE:
                    # GLM: prefer visible units already held next to a living allied ling.
                    held=any(b!=a and typ(live[b])==LING and dist(xy(live[b]),xy(f))<1.8 for b in live)
                    return d-1.8*min(peers,3)-1.4*held+2.2*(eid==BANE)
                support=sum(s['relations'][b][e]['smac_attack_available'] for b in live)
                return .65*d+.11*f['health']- .75*support+ 7*(damage[e]>=f['health']) -4*(kind==HYDRA and eid==BANE)+2.5*(kind==LING and eid==BANE)
            if legal:
                primary=min(legal,key=target_score);out[idx]=attack(primary)
                if u['weapon_cooldown_loops']<9:damage[primary]+=12 if kind==HYDRA else 5 if kind==LING else 35
                labels[a]='strike_'+primary;continue
            if foes:
                primary=min(foes,key=target_score)
                # Native auto-acquisition at the gap between command and weapon reach.
                native_edge=kind==HYDRA and any(r[e]['in_weapon_range'] is True for e in foes)
                if native_edge or self.cfg['auto']==2 and close<7.8:
                    out[idx]=1;labels[a]='acquire';continue
            point=self.anchor
            if self.spread and self.age<=13 and (dist(pos,self.anchor)>2 or self.cfg['corner']):
                intent='gather'
            elif self.cfg.get('wall') and self.age<26 and close>5.8:intent='hold'
            elif primary is not None:
                point=xy(foes[primary]);intent='approach'
                if self.cfg.get('wing') and kind==LING and r[primary]['distance']>3:
                    # Lateral endpoint toward opposite side of the engaged front.
                    allies=[xy(v) for b,v in live.items() if typ(v)==HYDRA]
                    if allies:
                        src=center(allies);dx=point[0]-src[0];dy=point[1]-src[1];dn=max(.1,hypot(dx,dy));sgn=1 if (pos[1]-src[1])*dx-(pos[0]-src[0])*dy>=0 else -1
                        point=[point[0]-sgn*1.45*dy/dn,point[1]+sgn*1.45*dx/dn]
            elif self.age>25:point=s['search_location'];intent='search'
            else:intent='hold'
            out[idx]=toward(s,a,point);labels[a]=intent
        return out,labels
