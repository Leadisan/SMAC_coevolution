"""NumPy inference of PyTorch GRUCell; local observations + shared legal role/goal messages."""
import json
from pathlib import Path
import numpy as np


def linear(x, weights, name):
    return x @ np.asarray(weights[name+'.weight'],np.float32).T + np.asarray(weights[name+'.bias'],np.float32)


def gru(x,h,w):
    a=x @ np.asarray(w['rnn.weight_ih'],np.float32).T + np.asarray(w['rnn.bias_ih'],np.float32)
    b=h @ np.asarray(w['rnn.weight_hh'],np.float32).T + np.asarray(w['rnn.bias_hh'],np.float32)
    ar,az,an=np.split(a,3,-1);br,bz,bn=np.split(b,3,-1)
    sig=lambda v: 1/(1+np.exp(-np.clip(v,-60,60)))
    r=sig(ar+br);z=sig(az+bz);n=np.tanh(an+r*bn)
    return (1-z)*n+z*h


class Policy:
    def __init__(self,path,goal=0):
        self.data=json.loads(Path(path).read_text());self.goal=goal
        self.version=self.data['version'];self.checkpoint_sha256=self.data['checkpoint_sha256']
        self.reset()
    def reset(self): self.hidden=np.zeros((5,64),np.float32)
    def augment(self,obs,critic):
        g=np.eye(3,dtype=np.float32)[self.goal]
        return np.concatenate([obs,np.tile(g,(len(obs),1))],-1),np.concatenate([critic,g])
    def act(self,obs,critic,mask,rng,deterministic=False):
        obs,critic=self.augment(obs,critic)
        # Dead actors have only no-op; do not preserve a dead unit's memory.
        alive=np.asarray(mask)[:,0]==0
        self.hidden*=alive[:,None];self.hidden_before=self.hidden.copy()
        w=self.data['actor'];h=gru(np.tanh(linear(obs,w,'encoder')),self.hidden,w)
        logits=linear(h,w,'head');self.hidden=h*alive[:,None]
        logits=np.where(np.asarray(mask,bool),logits,-1e9);logits-=logits.max(-1,keepdims=True)
        logp=logits-np.log(np.exp(logits).sum(-1,keepdims=True))
        c=self.data['critic'];value=linear(np.tanh(linear(critic,c,'encoder')),c,'head').item()
        prob=np.exp(logp).astype(float);prob/=prob.sum(-1,keepdims=True)
        acts=logp.argmax(-1) if deterministic else np.array([rng.choice(len(p),p=p) for p in prob])
        return acts.tolist(),logp[np.arange(len(acts)),acts].tolist(),value
