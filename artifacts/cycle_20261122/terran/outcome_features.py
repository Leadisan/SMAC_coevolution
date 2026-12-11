"""Team-visible Terran measurements for predicting the value of leaving the first-round deployment unchanged."""
import math
RADIUS={48:.375,51:.5625,54:.75};SHOT={48:5.,51:6.};MAX={48:45,51:125,54:150}
KEYS=['step','med','marauder','own_count','own_lost','own_hp','own_low','enemy_seen','remembered_enemy_hp','foe_low','spread','focus','enemy_focus','ready','trapped','injured_covered','damage_own','damage_foe','sight_age','own_front_hp','outnumbered']
def distance(a,b):return math.dist(a[1],b[1])
def can(a,b):return distance(a,b)<=SHOT[a[0]]+RADIUS[a[0]]+RADIUS[b[0]]
class State:
    def __init__(self):
        self.t=0;self.initial={};self.memory={};self.prev_a={};self.prev_e={};self.our_hit=0.;self.enemy_hit=0.;self.seen=0
    def update(self,own,foes):
        self.t+=1
        if not self.initial:self.initial={a:u[0] for a,u in own.items()}
        self.memory.update({e:(v,self.t) for e,v in foes.items()})
        g={a:u for a,u in own.items() if u[0]!=54};f={e:u for e,u in foes.items() if u[0]!=54};med=[x for x in own.values() if x[0]==54]
        if f:self.seen=self.t
        own_total=sum(MAX[k] for k in self.initial.values() if k!=54)
        us=sum(max(0,v[2]-(own[a][2] if a in own else 0)) for a,v in self.prev_a.items() if v[0]!=54)
        es=sum(max(0,self.prev_e[e][2]-v[2]) for e,v in f.items() if e in self.prev_e)
        self.our_hit=.72*self.our_hit+us;self.enemy_hit=.72*self.enemy_hit+es;self.prev_a=own;self.prev_e=foes
        observed=sum((MAX[v[0]]-v[2])*max(.22,1-(self.t-when)/40) for v,when in self.memory.values() if v[0]!=54)
        act={a:[e for e in f if can(u,f[e])] for a,u in g.items()};incoming={a:sum(can(z,u) for z in f.values()) for a,u in g.items()}
        output=[min(self.t,100)/50,len(med)/2,sum(v[0]==51 for v in g.values())/4,len(g)/5,1-len(g)/max(1,sum(k!=54 for k in self.initial.values())),sum(v[2] for v in g.values())/max(1,own_total),sum(v[2]<MAX[v[0]]*.50 for v in g.values())/3,len(f)/5,1-observed/max(1,own_total),sum(v[2]<MAX[v[0]]*.4 for v in f.values())/3,max((distance(a,b) for a in g.values() for b in g.values()),default=0)/32,
                max((sum(e in opts for opts in act.values()) for e in f),default=0)/5,max(incoming.values(),default=0)/5,sum(bool(act[a]) and v[3]<=8 for a,v in g.items())/5,sum(incoming[a]>1 and not act[a] for a in g)/3,sum(v[2]<.85*MAX[v[0]] and any(distance(v,m)<4.2 for m in med) for v in g.values())/3,self.our_hit/90,self.enemy_hit/90,min(16,self.t-self.seen)/16,min((v[2]/MAX[v[0]] for a,v in g.items() if incoming[a]),default=1),max(0,len(f)-len(g))/3]
        return output
