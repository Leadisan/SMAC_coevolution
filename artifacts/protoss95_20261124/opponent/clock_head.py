"""Build a four-decision public history to estimate the cooldown of a visible opponent."""
import math
from pathlib import Path
import numpy as np
TYPES=(73,74,4);stats={73:(.1,.5),74:(6,.625),4:(7.,1.)}
def dist(a,b):return math.hypot(a[0]-b[0],a[1]-b[1])
def life(u):return u[2]+u[3]
def eligible(v,u):
    return dist(v[1],u[1]) - stats[v[0]][0]-stats[v[0]][1]-stats[u[0]][1]
def damage(v,u):
    return (16 if v[0]==73 else 30 if v[0]==4 and u[0]==73 else 20 if v[0]==4 else 13 if u[0]==73 else 18)-(int(u[3]<=0)*(1 if v[0]==74 else 2))
class History:
    def __init__(self):
        self.us={};self.vs={};self.memory={}
    def step(self,us,vs,following):
        x={};next_memory={}
        losses={k:max(0.,life(self.us.get(k,u))-life(u)) for k,u in us.items()}
        for e,v in vs.items():
            if not us:continue
            target=following.get(e)
            if target not in us:target=min(us,key=lambda u:dist(us[u][1],v[1]))
            u=us[target];gap=eligible(v,u)
            others=[k for k in us if k!=target and eligible(v,us[k])<.8]
            covered=[f for f,w in vs.items() if eligible(w,u)<1.]
            old=self.vs.get(e,v);m=dist(v[1],old[1]);oldgap=eligible(old,self.us.get(target,u));volley=damage(v,u)
            struck=losses[target];nearby=sum(losses[k] for k in others)
            signals=[float(gap<.05),min(1.,max(0.,gap)/6),min(1.5,m),max(-1.,min(1.,oldgap-gap)),
                     min(2.,struck/volley),float(abs(struck-volley)<2.05),min(2.,nearby/max(14,volley)),
                     min(1.,(len(covered)-1)/3) if covered else 0.,float(struck>1 and len(covered)==1),
                     min(1.,sum(eligible(v,w)<1. for w in us.values())/4),
                     float(e in self.vs),float(target in self.us and e in self.vs and eligible(old,self.us[target])<.6)]
            past=self.memory.get(e,[]);stack=[signals]+past[:4];next_memory[e]=stack
            x[e]=[float(v[0]==t) for t in TYPES]+[k for vec in stack+[[0.]*len(signals)]*(5-len(stack)) for k in vec]
        self.us=us;self.vs=vs;self.memory=next_memory
        return x
class Predictor:
    def __init__(self,base,weight):
        self.base=base;self.mix=weight;self.history=History()
        with np.load(Path(__file__).with_name('clock.npz')) as m:self.weights=dict(m)
    def update(self,live,foes,follow):
        prior=self.base.update(live,foes,follow)
        def unit(u):return [u['unit_type_id'],[round(p,3) for p in u['position']],round(u['health'],3),round(u['shield'],3)]
        x=self.history.step({k:unit(u) for k,u in live.items()},{k:unit(u) for k,u in foes.items()},follow)
        if not x:return prior
        ks=list(x);w=self.weights
        z=np.asarray([x[k] for k in ks],dtype='f')
        z=np.einsum('bi,ij->bj',z,w['w0'],optimize=False)+w['b0'];z=z/(1+np.exp(-np.clip(z,-24,24)))
        z=np.einsum('bi,ij->bj',z,w['w1'],optimize=False)+w['b1'];z=z/(1+np.exp(-np.clip(z,-24,24)))
        out=np.einsum('bi,ij->bj',z,w['w2'],optimize=False)+w['b2']
        return {k:self.mix*min(31.,max(0.,30.*float(out[i,0])))+(1.-self.mix)*prior[k] for i,k in enumerate(ks)}
