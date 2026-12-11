"""Float32 NumPy execution of the frozen CPU learner's exported MLPs."""
import json
from pathlib import Path
import numpy as np


def network(x, spec):
    x = np.asarray(x,dtype=np.float32)
    if len(spec['layers']) != len(spec['activations']) or len(spec['layers']) != 3:
        raise ValueError('Invalid exported architecture')
    for layer, act in zip(spec['layers'],spec['activations']):
        x = x @ np.asarray(layer['weight'],dtype=np.float32).T + np.asarray(layer['bias'],dtype=np.float32)
        if act == 'tanh': x=np.tanh(x)
        elif act != 'identity': raise ValueError(act)
    return x


class Policy:
    def __init__(self,path):
        self.path=Path(path)
        self.data=json.loads(self.path.read_text())
        self.checkpoint_sha256=self.data['checkpoint_sha256']
        self.version=self.data['policy_version']

    def evaluate(self,obs,critic,mask):
        logits=network(obs,self.data['actor'])
        if not np.isfinite(logits).all() or (logits <= -1e8).any():
            raise ValueError('Nonfinite or extreme policy logits')
        mask=np.asarray(mask,dtype=bool)
        if logits.shape!=mask.shape or not mask.any(axis=-1).all():
            raise ValueError('Invalid physical masks')
        logits=np.where(mask,logits,np.float32(-1e9))
        shifted=logits-logits.max(axis=-1,keepdims=True)
        logp=shifted-np.log(np.exp(shifted).sum(axis=-1,keepdims=True))
        value=float(network(critic,self.data['critic']).reshape(-1)[0])
        if not np.isfinite(value): raise ValueError('Nonfinite critic')
        return logp,value

    def act(self,obs,critic,mask,rng,deterministic=False):
        logp,value=self.evaluate(obs,critic,mask)
        if deterministic: actions=logp.argmax(axis=-1)
        else:
            probabilities=np.exp(logp).astype(np.float64)
            probabilities/=probabilities.sum(axis=-1,keepdims=True)
            actions=np.array([rng.choice(len(p),p=p) for p in probabilities])
        chosen=logp[np.arange(len(actions)),actions]
        return actions.astype(int).tolist(),chosen.astype(float).tolist(),value
