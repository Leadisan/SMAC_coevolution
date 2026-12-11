"""Two-stage firing line and independent local skills under GLM's coverage/cluster constraints."""
from candidate import *
CONFIG={
 'quorum':(6,2,0,0),'speedgap':(10,2,1,0),'skirmish':(12,2,1,1),'cross':(8,3,1,2),
 'lance':(10,1,2,1),'tangent':(10,2,2,2),'isolated':(6,1,1,1),'duel':(8,2,0,1),
}
class Policy:
    needs_base=False
    def __init__(self,arm):
        self.depth,self.quorum,self.bmode,self.kite=CONFIG[arm];self.anchor=None;self.age=0; self.staged=False;self.target=None;self.visited=None
    def act(self,s,_):
        live={a:u for a,u in s['allies'].items() if u['alive']};foes=s['visible_enemies'];ans=[0]*5;lab={};self.age+=1
        if not live:return ans,lab
        ps=[xy(u) for u in live.values()];cent=center(ps)
        if self.anchor is None:
            diam=max(dist(x,y) for x in ps for y in ps)
            if diam>6:
                # Rear side is inferred purely from friendly starting layout.
                side=1.8 if cent[0]<16 else 30.2
                self.anchor=[side,median([v[1] for v in ps])]
            elif foes:self.anchor=vector(cent,center([xy(v) for v in foes.values()]),-self.depth)
            elif self.age<=3:
                return [1 if 'u'+str(i) in live else 0 for i in range(5)],{a:'await_visible' for a in live}
            else:self.anchor=[cent[0]-self.depth,cent[1]]
            self.anchor=[max(1.8,min(30.2,x)) for x in self.anchor]
        if not self.staged and (self.age>25 or sum(dist(p,self.anchor)<3.8 for p in ps)>=max(2,len(ps)-1)):
            self.staged=True
        if foes:
            def focus(e):
                f=foes[e];d=sorted(dist(p,xy(f)) for p in ps)
                n=sum(s['relations'][a][e]['smac_attack_available'] for a in live)
                return -.7*n+.45*d[0]+.3*d[min(1,len(ps)-1)]+.06*f['health']-1.15*(self.target==e)
            self.target=min(foes,key=focus);self.visited=xy(foes[self.target])
        reserves={e:0 for e in foes};station={}
        for a in sorted(live,key=lambda a:(typ(live[a])!=HYDRA,a)):
            u=live[a];kind=typ(u);pos=xy(u);idx=index(a);r=s['relations'][a];cd=u['weapon_cooldown_loops']
            legal=[e for e in foes if r[e]['smac_attack_available']]
            near=min((r[e]['distance'] for e in foes),default=100);mask=[e for e in foes if r[e]['in_weapon_range'] is True]
            support=lambda e:sum(s['relations'][b][e]['smac_attack_available'] for b in live)
            single=len(live)==1 and len(foes)==1
            def sel(e):
                f=foes[e];d=r[e]['distance'];nearby=sum(dist(xy(f),xy(g))<2.25 for g in foes.values())
                if kind==BANE:
                    return d-2.3*nearby*(nearby>=3)-1.7*any(typ(v)==LING and dist(xy(f),xy(v))<1.4 for v in live.values())-5*(self.bmode==2 and typ(f)==BANE)
                return .7*d+.09*f['health']-1.7*support(e)-1.5*(self.target==e) -5.5*(kind==HYDRA and typ(f)==BANE)+5.5*(reserves[e]>=f['health'])-.65*(kind==LING and typ(f)==HYDRA)
            # Early holding position requires real support for the first ground volley.
            stage=self.staged or dist(pos,self.anchor)<2.9
            if self.kite and kind!=BANE:
                if kind==HYDRA:
                    dangers=[e for e in foes if typ(foes[e]) in (LING,BANE) and r[e]['distance']< (3.3 if typ(foes[e])==LING else 4.1)]
                    kite=bool(dangers) and (cd>7 or self.kite==2 and typ(foes[dangers[0]])==BANE and near<2.9)
                else:
                    dangers=[e for e in foes if typ(foes[e])==BANE and r[e]['distance']<3.5];kite=bool(dangers)
                if kite:
                    def grade(q):
                        margin=min(dist(q,xy(foes[e])) for e in dangers)
                        return margin-.13*dist(q,self.anchor if not self.staged else cent)+.22*min(3,q[0],32-q[0],q[1],32-q[1])
                    opts=[(grade(q),m) for m,q in dirs(s,a).items()]
                    if opts and max(opts)[0]>grade(pos)+.14:
                        ans[idx]=max(opts)[1];lab[a]='duel_kite' if single else 'dodge';continue
            if legal:
                e=min(legal,key=sel);f=foes[e]
                if stage or support(e)>=self.quorum or (kind==HYDRA and mask and cd<=8) or kind==BANE and typ(f)==BANE:
                    ans[idx]=attack(e);lab[a]=('single_' if single else 'volley_')+e
                    if cd<=8:reserves[e]+=12 if kind==HYDRA else 35 if kind==BANE else 5
                    continue
            if kind==HYDRA and mask and (stage or cd<=8):
                ans[idx]=1;lab[a]='edge_acquire';continue
            if not self.staged:
                goal=self.anchor;intent='rendezvous'
            elif foes:
                e=min(foes,key=sel);goal=xy(foes[e]);intent='press'
                if kind==LING and any(typ(v)==HYDRA for v in live.values()) and support(e)<self.quorum and near>2.2:
                    ranged=[xy(v) for v in live.values() if typ(v)==HYDRA]
                    if min(dist(q,goal) for q in ranged)>6.1:
                        goal=min(ranged,key=lambda q:dist(q,pos));intent='wait_cover'
            else:
                goal=self.visited or self.anchor if self.age<33 else s['search_location'];intent='search'
            opts=dirs(s,a)
            def value(q):return dist(q,goal)+.65*sum(max(0,1.35-dist(q,b)) for b in station.values())
            z=min(((value(q),k,q) for k,q in opts.items()),default=None)
            if z and z[0]<value(pos)-.08:ans[idx]=z[1];station[a]=z[2]
            else:ans[idx]=1;station[a]=pos
            lab[a]=intent
        return ans,lab
