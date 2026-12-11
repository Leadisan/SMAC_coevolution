"""Outcome-fitted decision on the first feasible departure from the incumbent."""
from pathlib import Path
import json,math
HERE=Path(__file__).resolve().parent

def features(ally,foe,old,new,step,initial):
    switched=[i for i,(a,b) in enumerate(zip(old,new)) if a!=b]
    d=lambda a,b:math.dist(a[1],b[1])
    distances=[min(d(v,e) for e in foe.values()) for v in ally.values()]
    return dict(initial=initial,step=step,allies=len(ally),visible=len(foe),
        hydras=sum(v[0]==107 for v in ally.values()),banes=sum(v[0]==9 for v in ally.values()),lings=sum(v[0]==105 for v in ally.values()),
        contacts=sum(g<6 for g in distances),min_distance=min(distances),max_distance=max(distances),
        changed=len(switched),old_shots=sum(old[i]>=6 for i in switched),new_shots=sum(new[i]>=6 for i in switched),
        stop_moved=sum(old[i]==1 and 2<=new[i]<=5 for i in switched),near_ready=sum(v[0]==107 and v[3]<=8 and min(d(v,e) for e in foe.values())<=6 for v in ally.values()),
        health=sum(v[2] for v in ally.values()),enemy_health=sum(v[2] for v in foe.values()))
def choose(tree,f):
    while 'key' in tree:tree=tree['left' if f[tree['key']]<=tree['cut'] else 'right']
    return tree['apply']
def compact(ally):
    return float(max(math.dist(v[1],w[1]) for v in ally.values() for w in ally.values())<=6)
def slim(units):
    return {k:[u['unit_type_id'],u['position'],u['health'],u.get('weapon_cooldown_loops')] for k,u in units.items() if u.get('alive',True)}
class Controller:
    needs_base=False
    def __init__(self,name):
        from swarm_policy import Controller as Joint
        from forecast import Policy as Original
        self.base=Original('forecast');self.active=Joint('joint_focus');self.released=None;self.step=-1;self.comp=None
        lock=json.loads((HERE/(name+'.json')).read_text());self.rules=lock['trees'];self.need=lock['votes']
    def act(self,s,unused):
        self.step+=1
        if self.released is not None:return (self.active if self.released else self.base).act(s,unused)
        old,log=self.base.act(s,unused);new,nlog=self.active.act(s,unused)
        ally=slim(s['allies'])
        if self.comp is None:self.comp=compact(ally)
        if old==new:return old,log
        f=features(ally,slim(s['visible_enemies']),old,new,self.step,self.comp)
        self.released=sum(choose(t,f) for t in self.rules)>=self.need
        return (new if self.released else old),{'accepted':self.released,'features':f}
