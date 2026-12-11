"""PPO trainer for the residual combat policy. Runs in .venv-coevolution (PyTorch).

rl/train.py <max updates> : consumes rollout shards written by the workers, updates the per-unit network and the
central value, and replaces rl/weights/current.npz after every update (workers reload it between episodes).
The baseline command keeps a fixed logit prior, so the policy is the baseline unless the network learns otherwise.
"""
import glob
import json
import os
import sys
import time
from pathlib import Path

import numpy as np
import torch

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import rlnet  # noqa: E402
import rlfeat  # noqa: E402

PRIOR, GAMMA, LAM, CLIP, LR, EPOCHS, MINIBATCH, VCOEF, SHAPE = 4.2, float(os.environ.get('RL_GAMMA', .997)), .95, .15, float(os.environ.get('RL_LR', 2e-4)), 3, 8, .5, .5
SHARDS_MIN, SHARDS_MAX, SNAPSHOT = int(os.environ.get('RL_MIN', 12)), int(os.environ.get('RL_MAX', 20)), int(os.environ.get('RL_SNAP', 150))
H = rlnet.H


class Net(torch.nn.Module):
    def __init__(self, weights):
        super().__init__()
        for key, value in weights.items():
            setattr(self, key, torch.nn.Parameter(torch.tensor(np.asarray(value, np.float32))))

    def export(self):
        return {key: getattr(self, key).detach().cpu().numpy() for key in ('W1', 'b1', 'W2', 'b2', 'W3', 'b3', 'W4', 'b4')}

    def forward(self, x):
        h2 = torch.tanh(torch.tanh(x @ self.W1 + self.b1) @ self.W2 + self.b2)
        return h2, h2 @ self.W3 + self.b3

    def value(self, h2, alive):
        pooled = (h2 * alive.unsqueeze(-1)).sum(1) / alive.sum(1).clamp(min=1.).unsqueeze(-1)
        return torch.tanh(pooled @ self.W4 + self.b4)[:, 0]


def batch(files):
    """Stack shards into padded arrays; every episode has T+1 health observations."""
    rows = []
    T = 0
    for f in files:
        with np.load(f) as d:
            for b, length in enumerate(d['length']):
                rows.append(dict(x=d['x'][b, :length], mask=d['mask'][b, :length], base=d['base'][b, :length], act=d['act'][b, :length],
                                 logp=d['logp'][b, :length], val=d['val'][b, :length], own=d['own'][b, :length + 1], enemy=d['enemy'][b, :length + 1],
                                 outcome=float(d['outcome'][b]), seed=int(d['seed'][b])))
                T = max(T, length)
    B, D = len(rows), rlnet.DIM
    out = dict(x=np.zeros((B, T, 5, D), np.float32), mask=np.zeros((B, T, 5, 11), bool), base=np.zeros((B, T, 5), np.int64),
               act=np.zeros((B, T, 5), np.int64), logp=np.zeros((B, T, 5), np.float32), val=np.zeros((B, T), np.float32),
               own=np.zeros((B, T + 1), np.float32), enemy=np.zeros((B, T + 1), np.float32), valid=np.zeros((B, T), bool),
               outcome=np.zeros(B, np.float32), length=np.zeros(B, np.int64), seed=np.zeros(B, np.int64))
    for b, r in enumerate(rows):
        t = len(r['val'])
        for key in ('x', 'mask', 'base', 'act', 'logp'):
            out[key][b, :t] = r[key]
        out['val'][b, :t] = r['val']
        out['own'][b, :t + 1] = r['own']
        out['enemy'][b, :t + 1] = r['enemy']
        out['valid'][b, :t] = True
        out['outcome'][b], out['length'][b], out['seed'][b] = r['outcome'], t, r['seed']
    return out


def rewards_and_advantages(data):
    B, T = data['valid'].shape
    own, enemy, valid, length = data['own'], data['enemy'], data['valid'], data['length']
    scale_own = np.where(own[:, 0] > 0, own[:, 0], 1.)
    scale_enemy = np.where(enemy[:, 0] > 0, enemy[:, 0], 1.)
    r = SHAPE * ((enemy[:, :T] - enemy[:, 1:T + 1]) / scale_enemy[:, None] - (own[:, :T] - own[:, 1:T + 1]) / scale_own[:, None])
    r = r * valid
    r[np.arange(B), length - 1] += data['outcome']
    value = np.concatenate([np.where(valid, data['val'], 0.), np.zeros((B, 1), np.float32)], 1)  # a zero value after the last padded beat
    adv = np.zeros((B, T), np.float32)
    last = np.zeros(B, np.float32)
    for t in range(T - 1, -1, -1):
        notlast = (t + 1 < length)
        next_value = np.where(notlast, value[:, t + 1], 0.)
        delta = r[:, t] + GAMMA * next_value - value[:, t]
        last = np.where(valid[:, t], delta + GAMMA * LAM * last, 0.)
        adv[:, t] = last
    return r, adv, value[:, :T] + adv


def to_torch(data, adv, ret, device):
    return (torch.tensor(data['x'], device=device), torch.tensor(data['mask'], device=device), torch.tensor(data['base'], device=device),
            torch.tensor(data['act'], device=device), torch.tensor(data['logp'], device=device), torch.tensor(data['val'], device=device),
            torch.tensor(adv, device=device), torch.tensor(ret, device=device), torch.tensor(data['valid'], device=device))


def update(net, opt, data, adv, ret, device):
    B = data['valid'].shape[0]
    idx = np.arange(B)
    stats = dict(approx_kl=0., clip=0., vloss=0., entropy=0., n=0)
    for _ in range(EPOCHS):
        np.random.shuffle(idx)
        for start in range(0, B, MINIBATCH):
            sel = torch.tensor(idx[start:start + MINIBATCH], device=device)
            x, mask, base, act, logp_old, _, A, R, valid = to_torch(data, adv, ret, device)
            x, mask, base, act, logp_old, A, R, valid = x[sel], mask[sel], base[sel], act[sel], logp_old[sel], A[sel], R[sel], valid[sel]
            alive = mask.any(-1)
            Bs, Ts = valid.shape
            h2, logits = net(x.reshape(-1, x.shape[-1]))
            logits = logits.reshape(Bs, Ts, 5, 11).masked_fill(~mask, -1e9)
            logits = logits + torch.zeros_like(logits).scatter(-1, base.unsqueeze(-1), PRIOR)
            logp = torch.log_softmax(logits, dim=-1).gather(3, act.unsqueeze(-1))[:, :, :, 0]
            value = net.value(h2.reshape(Bs, Ts, 5, H), alive.float())
            ratio = torch.exp(logp - logp_old)
            a = A.unsqueeze(-1).expand(-1, -1, 5)
            surr1 = ratio * a
            surr2 = torch.clamp(ratio, 1 - CLIP, 1 + CLIP) * a
            policy = -(torch.minimum(surr1, surr2) * alive).sum() / alive.sum()
            vloss = ((value - R) ** 2 * valid).sum() / valid.sum()
            probs = torch.softmax(logits, dim=-1)
            entropy = (-(probs * torch.log(probs + 1e-9)) * mask).sum() / mask.sum()
            loss = policy + VCOEF * vloss - 1e-3 * entropy
            opt.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(net.parameters(), .5)
            opt.step()
            with torch.no_grad():
                single = ((logp_old - logp) * alive).sum() / alive.sum()
                clipped = (((ratio - 1).abs() > CLIP) & alive).sum() / alive.sum()
            stats['approx_kl'] += float(single) / (EPOCHS * np.ceil(B / MINIBATCH))
            stats['clip'] += float(clipped) / (EPOCHS * np.ceil(B / MINIBATCH))
            stats['vloss'] += float(vloss) / (EPOCHS * np.ceil(B / MINIBATCH))
            stats['entropy'] += float(entropy) / (EPOCHS * np.ceil(B / MINIBATCH))
    return stats


def main(max_updates):
    device = 'cuda' if torch.cuda.is_available() else 'cpu'
    weights = dict(np.load(HERE / 'weights' / 'current.npz'))
    net = Net(weights).to(device)
    opt = torch.optim.AdamW(net.parameters(), lr=LR)
    log = open(HERE / 'train_log.jsonl', 'a')
    seen = set()
    for u in range(1, max_updates + 1):
        while True:
            files = sorted(f for f in glob.glob(str(HERE / 'rollouts' / 'w*_*.npz')) if f not in seen)
            if len(files) >= SHARDS_MIN:
                break
            time.sleep(5)
        files = files[:SHARDS_MAX]
        seen.update(files)
        data = batch(files)
        for f in files:
            os.remove(f)
        seen = set(f for f in seen if os.path.exists(f))
        r, adv, ret = rewards_and_advantages(data)
        flat = adv[data['valid']]
        adv = ((adv - flat.mean()) / (flat.std() + 1e-6)).astype(np.float32)
        stats = update(net, opt, data, adv, ret, device)
        alive = data['mask'].any(-1) & data['valid'][..., None]
        dev = ((data['act'] != data['base']) & alive).sum() / max(1, alive.sum())
        out = dict(update=u, episodes=int(len(data['length'])), win_rate=float((data['outcome'] > 0).mean()),
                   mean_length=float(data['length'].mean()), deviation=float(dev), shaped=float(r.sum(1).mean()), **stats)
        log.write(json.dumps(out) + '\n')
        log.flush()
        print(json.dumps(out), flush=True)
        tmp = HERE / 'weights' / 'current.tmp.npz'
        np.savez(tmp, **net.export())
        os.replace(tmp, HERE / 'weights' / 'current.npz')
        if u % SNAPSHOT == 0:
            np.savez(HERE / 'weights' / ('snap_%d.npz' % u), **net.export())


if __name__ == '__main__':
    main(int(sys.argv[1]))
