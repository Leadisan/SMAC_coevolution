"""Defer or commit at the first actual command divergence of each available skill."""
import math
from decision import BASE, HERE, child, first_change, read, slim

REACH = {4: 7., 73: .1, 74: 6.}
RADIUS = {4: 1., 73: .5, 74: .625}
MOVE = {2: (0,1), 3: (0,-1), 4: (1,0), 5:(-1,0)}

def gap(u, v, origin=None):
    return math.dist(u[1] if origin is None else origin, v[1])-REACH[u[0]]-RADIUS[u[0]]-RADIUS[v[0]]

def features(own, foes, before, after, step):
    f = first_change(own, foes, before, after, step)
    acts = [i for i,(b,c) in enumerate(zip(before,after)) if b!=c]
    i=acts[0]; actor=own['u'+str(i)]; b,c=before[i],after[i]
    pos=actor[1]; old=foes.get('e'+str(b-6)); new=foes.get('e'+str(c-6))
    close=min(foes.values(), key=lambda e:gap(e,actor), default=None)
    endangered=sum(gap(e,actor)<1 for e in foes.values())
    buddies=[v for j,v in own.items() if j!='u'+str(i)]
    def reach_count(t):
        return sum(gap(w,t)<.25 for w in buddies) if t else -1
    def flanking(cmd):
        if cmd not in MOVE or close is None:return 0.
        dot=MOVE[cmd]
        return math.dist([pos[k]+dot[k]*1.6 for k in range(2)],close[1])-math.dist(pos,close[1])
    f.update(threats=endangered, closing_threats=sum(1<=gap(w,actor)<3.25 for w in foes.values()),
             old_gap=gap(actor,old) if old else 12., new_gap=gap(actor,new) if new else 12.,
             old_kind=old[0] if old else 0, new_kind=new[0] if new else 0,
             old_hp=old[2]+old[3] if old else -1., new_support=reach_count(new), old_support=reach_count(old),
             old_dodge=flanking(b),new_dodge=flanking(c),ready_helpers=sum(v[4]<=8 for v in buddies),
             actor_shield=actor[3],visible_energy=sum(v[2]+v[3] for v in foes.values()),
             target_incoming=sum(before[j]==c for j in range(5) if j!=i) if new else -1,
             local_threat_hp=close[2]+close[3] if close else -1.)
    return f

def chosen_value(tree, f, risk):
    while 'f' in tree:
        tree=tree['y'] if f[tree['f']]<=tree['cut'] else tree['n']
    n,won,lost=tree['samples'],tree['gains'],tree['losses']
    return (won-lost-risk*math.sqrt(won+lost+1))/(n+10)

def proposal(models, opportunities, risk, threshold):
    scores=[(chosen_value(models[a],f,risk),a) for a,f in opportunities.items()]
    if not scores:return None
    val,a=max(scores,key=lambda x:(x[0],x[1]))
    return a if val>threshold else None

class TeamPolicy:
    def __init__(self, variant):
        self.config=read(HERE/'models'/(variant+'.json'))
        self.baseline=child(BASE)
        self.open={a:child(a) for a in self.config['trees']}
        self.selected=None;self.step=0;self.telemetry={}
    def act(self,payload,base_actions):
        self.step+=1
        if self.selected:return self.selected.act(payload,base_actions)
        b=self.baseline.act(payload,base_actions.copy())
        if not self.open:return b
        new={a:k.act(payload,base_actions.copy()) for a,k in self.open.items()}
        changed={a:c for a,c in new.items() if c!=b}
        if not changed:return b
        state=payload['state'];own=slim(state['allies']);foes=slim(state['visible_enemies'])
        fs={a:features(own,foes,b,c,self.step) for a,c in changed.items()}
        a=proposal(self.config['trees'],fs,self.config['risk'],self.config['threshold'])
        self.telemetry={'step':self.step,'available':list(fs),'committed':a}
        if a:
            self.selected=self.open[a];return new[a]
        for a in changed:del self.open[a]
        return b
