"""NumPy inference ABI shared by native SC2 sampling and deterministic evaluation."""
import hashlib
import json
from pathlib import Path
import numpy as np

HIDDEN = 32

def load_json(path):
    return json.loads(Path(path).read_text())

def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()

def save_json(path, data):
    with Path(path).open('x') as stream:
        json.dump(data, stream, ensure_ascii=False, allow_nan=False)

def hot(index, size):
    vector = np.zeros(size, dtype=np.float32)
    vector[index] = 1
    return vector

def features(env, payload, owner, target, elapsed, previous, critic=True):
    state = payload['state']
    actor = state['allies'][f'u{owner}']
    enemy = state['visible_enemies'].get(f'e{target}')
    offset = ((np.asarray(enemy['position']) - actor['position']) / 12
              if enemy else np.zeros(2))
    context = np.r_[hot(target,5), offset, float(enemy is not None),
                    elapsed / 4, actor['weapon_cooldown_loops'] / 32,
                    actor['effective_health'] / (actor['max_health'] + actor['max_shield'])]
    obs = np.r_[env.get_obs_agent(owner), context, hot(previous[owner],11)].astype(np.float32)
    global_state = np.r_[env.get_state(), hot(owner,5), context].astype(np.float32) if critic else None
    return obs, global_state

class Policy:
    def __init__(self, data):
        self.w = {k: np.asarray(v, np.float32) for k,v in data['state'].items()}
        self.version = data['version']
        self.reset()

    @classmethod
    def load(cls,path):
        return cls(load_json(path))

    def reset(self):
        self.hidden = np.zeros(HIDDEN, np.float32)

    def act(self, obs, mask, rng, deterministic):
        w = self.w
        pre = self.hidden.copy()
        h = np.tanh(w['rnn.weight_ih'] @ obs + w['rnn.bias_ih'] +
                    w['rnn.weight_hh'] @ pre + w['rnn.bias_hh'])
        self.hidden = h
        logits = w['head.weight'] @ h + w['head.bias']
        logits = np.where(mask, logits, -1e9)
        prob = np.exp((logits - logits.max()).astype('float64'))
        prob /= prob.sum()
        action = int(prob.argmax() if deterministic else rng.choice(len(prob),p=prob))
        return action, float(np.log(prob[action])), pre
