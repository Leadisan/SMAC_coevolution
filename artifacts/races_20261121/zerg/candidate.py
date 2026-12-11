"""Public-observation Zerg micro. Freeze config per evaluated arm."""
from math import dist,hypot
from statistics import median
from current.skills.movement_scoring import predicted_move
HYDRA,LING,BANE=107,105,9

def index(u):return int(u[1:])
def attack(e):return 6+index(e)
def xy(u):return u['position']
def typ(u):return u['unit_type_id']
def center(ps):return [sum(p[i] for p in ps)/len(ps) for i in (0,1)]
def vector(origin,dest,amount):
    dx,dy=dest[0]-origin[0],dest[1]-origin[1];n=hypot(dx,dy)
    return [origin[0]+amount*dx/max(.01,n),origin[1]+amount*dy/max(.01,n)]
def dirs(s,a):return {int(k):predicted_move(s,a,k)['destination'] for k in s['movement_candidates'][a]}
def toward(s,a,point,margin=.15):
    pos=xy(s['allies'][a]);base=dist(pos,point);moves=[(dist(x,point),k) for k,x in dirs(s,a).items()]
    if not moves:return 1
    d,k=min(moves)
    return k if d+margin<base else 1

PARAMS={
 'muster':dict(open='muster',kite=False,priority=0),
 'guard':dict(open='muster',kite=True,priority=1),
 'ambush':dict(open='wait',kite=True,priority=1),
 'bank':dict(open='bank',kite=True,priority=1),
 'press':dict(open='press',kite=False,priority=1),
 'bait':dict(open='muster',kite=True,priority=1,hurt=True),
}

class Policy:
    needs_base=False
    def __init__(self,arm):
        self.arm=arm;self.cfg=PARAMS[arm];self.age=0;self.anchor=None;self.assembled=False
    def setup(self,live):
        ps=[xy(u) for u in live.values()];c=center(ps);diam=max(dist(a,b) for a in ps for b in ps)
        profile=self.cfg['open'];self.compact=diam<6
        if profile=='bank':
            self.anchor=vector(c,[16,16],-4) if not self.compact else c
        else:self.anchor=c
        self.anchor=[max(2,min(30,x)) for x in self.anchor]
    def act(self,s,old):
        self.age+=1;live={a:u for a,u in s['allies'].items() if u['alive']};foes=s['visible_enemies']
        if self.anchor is None:self.setup(live)
        if not live:return [0]*5,'end'
        labels={};out=[0]*5;prof=self.cfg['open']; xyfoe={e:xy(v) for e,v in foes.items()}
        if not self.assembled:
            if prof=='press':self.assembled=True
            elif max(dist(xy(u),self.anchor) for u in live.values())<3.5:self.assembled=True
            elif self.age>18:self.assembled=True
        centroid=center([xy(u) for u in live.values()]);reserve={e:0 for e in foes}
        order=sorted(live,key=lambda a:(typ(live[a])!=HYDRA,live[a]['weapon_cooldown_loops'],a))
        for a in order:
            u=live[a];kind=typ(u);origin=xy(u);i=index(a);r=s['relations'][a];cd=u['weapon_cooldown_loops']
            legal=[e for e in foes if r[e]['smac_attack_available']]
            physical=[e for e in legal if r[e]['in_weapon_range'] is True or kind==BANE and r[e]['distance']<1.2]
            near=min((r[e]['distance'] for e in foes),default=100)
            if (not self.assembled and prof!='wait' and not physical) or not foes:
                p=self.anchor if (not self.assembled or self.age<20 and prof!='press') else s['search_location']
                out[i]=toward(s,a,p);labels[a]='gather';continue
            if prof=='wait' and not legal and self.age<15:
                out[i]=1;labels[a]='wait';continue
            def score(e):
                f=foes[e];d=r[e]['distance'];t=typ(f)
                if kind==BANE:
                    density=sum(max(0,1-dist(xy(f),xy(g))/2.4) for g in foes.values())
                    return d-2.6*density+1.8*(t==BANE)-.4*(t==HYDRA)
                hp=f['health'];avail=5 if kind==LING else 12
                kill=(hp<=avail+.1)
                if not self.cfg['priority']:return d+.065*hp
                return d+.038*hp-2.0*kill + 6*(reserve[e]>=hp)-3.7*(kind==HYDRA and t==BANE and d<=5.1)+1.5*(kind==LING and t==BANE)
            opp=min(foes,key=score)
            if self.cfg['kite'] and kind!=BANE:
                candidates=[e for e in foes if typ(foes[e])==BANE and r[e]['distance']<3.6 or
                            kind==HYDRA and typ(foes[e])==LING and r[e]['distance']<3.1 and cd>8]
                hurt=self.cfg.get('hurt') and len(live)>1 and u['health_lost_since_previous_decision']>0 and u['health']<u['max_health']*.62
                if hurt:candidates+= [min(foes,key=lambda e:r[e]['distance'])]
                if candidates and (cd>8 or not physical or kind==LING and typ(foes[candidates[0]])==BANE or hurt):
                    avoid=[xy(foes[e]) for e in set(candidates)]
                    fn=lambda point:min(dist(point,x) for x in avoid)-.04*dist(point,centroid)
                    paths=[(fn(q),k) for k,q in dirs(s,a).items()]
                    if paths and max(paths)[0]>fn(origin)+.12:
                        out[i]=max(paths)[1];labels[a]='cooldown_or_bane_escape';continue
            if legal:
                target=min(legal,key=score);out[i]=attack(target)
                if cd<=8:reserve[target]+=5 if kind==LING else 12 if kind==HYDRA else 35
                labels[a]='fire_'+target;continue
            target=opp
            if not self.assembled and dist(origin,self.anchor)>2:point=self.anchor
            else:point=xy(foes[target])
            out[i]=toward(s,a,point);labels[a]='approach_'+target
        return out,labels
