"""Choose a public rally by friendly arrival time, then use native STOP or targeted volleys."""
from candidate import *
from dispatch import Router
CONFIG={'line':(0,0,0),'line_splash':(1,1,0),'line_shot':(1,1,1),'line_draw':(2,1,1),'line_native':(0,2,0),'line_pincer':(2,2,1)}
class Policy:
    needs_base=False
    def __init__(self,mode):
        self.formation,self.autofire,self.split=CONFIG[mode];self.age=0;self.anchor=None;self.assign={};self.target=None;self.holds=0
    def act(self,s,old):
        self.age+=1;live={a:u for a,u in s['allies'].items() if u['alive']};foes=s['visible_enemies'];stations={};out=[0]*5;lab={};ps=[xy(v) for v in live.values()];cen=center(ps);mid=[16,16]
        if self.anchor is None:
            self.tight=max(dist(p,q) for p in ps for q in ps)<6
            if self.tight:
                self.anchor=cen;self.dir=[1,0]
            else:
                # Reflect layout prior, without identity matching, scenario coordinates, or hidden enemy data.
                sgn=-1 if cen[0]<16 else 1;self.dir=[-sgn,0]
                xx=max(2.5,min(29.5,cen[0]+4.5*sgn));points=[[xx,yy] for yy in range(3,30,2)]
                def rank(q):
                    arrival=sorted((abs(q[0]-p[0])+abs(q[1]-p[1]))/(1.13 if typ(u)==HYDRA else 1.46) for p,u in zip(ps,live.values()))
                    return .48*arrival[2]+.22*arrival[3]+.18*arrival[4]+.12*arrival[1]
                self.anchor=min(points,key=rank)
        if foes and self.tight and self.age<5:
            self.dir=vector([0,0],[center([xy(v) for v in foes.values()])[i]-cen[i] for i in (0,1)],1)
        counts={};idxkind={}
        for a,u in live.items():
            k=typ(u);idxkind[a]=counts.get(k,0);counts[k]=idxkind[a]+1
        for a,u in live.items():
            q=self.anchor.copy();k=typ(u)
            if self.formation:
                depth=0 if k==HYDRA else (1.3 if k==LING else 2.8)
                lateral=(idxkind[a]-(counts[k]-1)/2)*(1.4+1.1*self.split)
                for i in (0,1):q[i]+=self.dir[i]*depth+([-self.dir[1],self.dir[0]][i])*lateral
            stations[a]=[max(1.3,min(30.7,v)) for v in q]
        reserved={e:0 for e in foes}
        for a in sorted(live,key=lambda x:(typ(live[x])==BANE,typ(live[x])==LING,x)):
            u=live[a];p=xy(u);k=typ(u);i=index(a);r=s['relations'][a];cd=u['weapon_cooldown_loops'];opts=dirs(s,a)
            if not foes:
                q=stations[a] if self.age<32 else mid;out[i]=toward(s,a,q,.25);lab[a]='rally';continue
            def rank(e):
                v=foes[e];q=xy(v);d=r[e]['distance']
                this=sum(s['relations'][b][e]['smac_attack_available'] for b in live)
                neighbors=sum(dist(xy(t),q)<2.3 for t in foes.values())
                if k==BANE:return d-2.4*neighbors-1.5*(typ(v)==HYDRA)
                return .65*d+.085*v['health']-1.2*this-3.5*(k==HYDRA and typ(v)==BANE)+4*(reserved[e]>=v['health'])-.9*(self.assign.get(a)==e)
            legal=[e for e in foes if r[e]['smac_attack_available']];f=min(foes,key=rank);nearest=min(foes,key=lambda e:r[e]['distance']);distance=r[nearest]['distance']
            if self.split and k!=BANE:
                bad=[e for e,v in foes.items() if typ(v)==BANE and r[e]['distance']<4.4]
                # Spread away from allies if the combat zone overlaps the incoming burst.
                if bad and any(b!=a and dist(p,xy(v))<2.8 for b,v in live.items()):
                    def clear(q):
                        d=min(dist(q,xy(foes[e])) for e in bad);space=min(dist(q,xy(v)) for b,v in live.items() if b!=a)
                        return min(4.3,d)+1.1*min(3.2,space)
                    new=max(((clear(q),j) for j,q in opts.items()),default=None)
                    if new and new[0]>clear(p)+.3 and (k==LING or cd>=6 or distance<2.4):
                        out[i]=new[1];lab[a]='space_burst';continue
            if self.formation>=2 and k!=BANE and (cd>=7 or k==LING):
                caught=[e for e in foes if r[e]['distance']<(5.8 if typ(foes[e])==HYDRA else 2.8) and all(r[e]['distance']<=s['relations'][b][e]['distance']+.1 for b in live)]
                if len(caught)>=2 and len(live)>1:
                    def escape(q):return min(dist(q,xy(foes[e])) for e in caught)-.13*dist(q,cen)
                    best=max(((escape(q),j) for j,q in opts.items()),default=None)
                    if best and best[0]>escape(p)+.2:out[i]=best[1];lab[a]='focused_withdraw';continue
            edge=k==HYDRA and any(r[e]['in_weapon_range'] is True for e in foes)
            gather=self.age<21 and not self.tight and dist(p,stations[a])>2
            if legal and (not gather or k==HYDRA or k==BANE or sum(s['relations'][b][nearest]['distance']<5.8 for b in live)>=2):
                e=min(legal,key=rank);self.assign[a]=e;out[i]=attack(e)
                if self.autofire==2 and k!=BANE and len(legal)==1 and r[e]['in_weapon_range'] is True:out[i]=1
                if cd<=7:reserved[e]+=12 if k==HYDRA else 5 if k==LING else 35
                lab[a]='shoot';continue
            if edge or self.autofire and distance<(6.3 if k==HYDRA else 2.2) and not gather:
                out[i]=1;lab[a]='native_acquire';continue
            if gather:q=stations[a];tag='rally'
            elif self.age<26 and (not self.tight or self.age<10) and (distance>6.4 or k!=BANE and k!=HYDRA and distance>2.7):
                q=stations[a];tag='station'
            else:q=xy(foes[f]);tag='contact'
            out[i]=toward(s,a,q,.20);lab[a]=tag
        return out,lab
