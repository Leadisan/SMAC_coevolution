"""PPO trainer, second version. Runs in .venv-coevolution (PyTorch).

RL_ARM=<memless|hist|histrev> selects the feature variant and the run directory rl/runs/<arm>/.
Reward: the game's result only (win 1, anything else 0), undiscounted. The critic estimates, at every beat and
from information up to that beat, whether the game will be won; its output is [batch, beat]. The advantage of a
beat is the result minus that estimate. The baseline command keeps a fixed logit prior.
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
import rlnet2  # noqa: E402
import rlfeat2  # noqa: E402

CLIP, EPOCHS, MINIBATCH, VCOEF = .15, 3, 8, .5
LR = float(os.environ.get('RL_LR', 3e-4))
SHARDS_MIN, SHARDS_MAX, SNAPSHOT = int(os.environ.get('RL_MIN', 10)), int(os.environ.get('RL_MAX', 16)), int(os.environ.get('RL_SNAP', 100))
ARM = os.environ.get('RL_ARM', 'memless')
TAG = os.environ.get('RL_TAG', 'lr3e-4')
FEAT = os.environ.get('RL_FEAT', ARM)
DIM, H = rlfeat2.DIMS[FEAT], rlfeat2.HIDDENS[FEAT]
RUN = HERE / 'runs' / ARM
# the prior is calibrated per arm on real states so that every arm starts from the same deviation rate
PRIOR = float((RUN / 'prior.txt').read_text()) if (RUN / 'prior.txt').exists() else 4.2
TMAX = 230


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
        """h2 [B, T, 5, H], alive [B, T, 5] -> [B, T]: pooled over units at each beat."""
        alive = alive.unsqueeze(-1)
        pooled = (h2 * alive).sum(2) / alive.sum(2).clamp(min=1.)
        return torch.tanh(pooled @ self.W4 + self.b4)[..., 0]


def batch(files):
    rows, T = [], 0
    for f in files:
        with np.load(f) as d:
            for b, length in enumerate(d['length']):
                rows.append({k: d[k][b, :length] for k in ('x', 'mask', 'alive', 'base', 'act', 'logp', 'val')})
                rows[-1].update(outcome=float(d['outcome'][b]), seed=int(d['seed'][b]))
                T = max(T, length)
    B = len(rows)
    out = dict(x=np.zeros((B, T, 5, DIM), np.float32), mask=np.zeros((B, T, 5, 11), bool), alive=np.zeros((B, T, 5), bool),
               base=np.zeros((B, T, 5), np.int64), act=np.zeros((B, T, 5), np.int64), logp=np.zeros((B, T, 5), np.float32),
               val=np.zeros((B, T), np.float32), valid=np.zeros((B, T), bool), outcome=np.zeros(B, np.float32),
               length=np.zeros(B, np.int64), seed=np.zeros(B, np.int64))
    for b, r in enumerate(rows):
        t = len(r['val'])
        for key in ('x', 'mask', 'alive', 'base', 'act', 'logp', 'val'):
            out[key][b, :t] = r[key]
        out['valid'][b, :t] = True
        out['outcome'][b], out['length'][b], out['seed'][b] = r['outcome'], t, r['seed']
    assert out['x'].shape[1] <= TMAX
    return out


def critic_report(data):
    """Brier score of the rollout critic against the result, by beat bucket, and the constant base-rate score."""
    v, o, beat = data['val'], data['outcome'], np.arange(data['valid'].shape[1])[None, :]
    report = {}
    for name, sel in (('all', data['valid']), ('beats<=20', data['valid'] & (beat < 20)), ('beats21-40', data['valid'] & (beat >= 20) & (beat < 40)),
                      ('beats>40', data['valid'] & (beat >= 40))):
        if sel.sum() == 0:
            continue
        p = v[sel]
        y = np.broadcast_to(o[:, None], v.shape)[sel]
        base = y.mean()
        report[name] = dict(brier=float(((p - y) ** 2).mean()), base=float(((base - y) ** 2).mean()), n=int(sel.sum()))
    return report


def update(net, opt, data, device):
    B = len(data['outcome'])
    adv = (data['outcome'][:, None] - data['val']) * data['valid']
    flat = adv[data['valid']]
    adv = ((adv - flat.mean()) / (flat.std() + 1e-6)).astype(np.float32)
    target = torch.tensor(np.broadcast_to(data['outcome'][:, None], data['valid'].shape).copy(), device=device)
    adv = torch.tensor(adv, device=device)
    x, mask = torch.tensor(data['x'], device=device), torch.tensor(data['mask'], device=device)
    alive, base, act, logp_old = (torch.tensor(data[k], device=device) for k in ('alive', 'base', 'act', 'logp'))
    valid = torch.tensor(data['valid'], device=device)
    idx = np.arange(B)
    stats = dict(approx_kl=0., clip=0., vloss=0., entropy=0.)
    steps = EPOCHS * int(np.ceil(B / MINIBATCH))
    for _ in range(EPOCHS):
        np.random.shuffle(idx)
        for start in range(0, B, MINIBATCH):
            sel = torch.tensor(idx[start:start + MINIBATCH], device=device)
            xs, ms, als, bs, acs, lps, As, Rs, Vs = (t[sel] for t in (x, mask, alive, base, act, logp_old, adv, target, valid))
            Bs, Ts = Vs.shape
            h2, logits = net(xs.reshape(-1, DIM))
            logits = logits.reshape(Bs, Ts, 5, 11).masked_fill(~ms, -1e9)
            logits = logits + torch.zeros_like(logits).scatter(-1, bs.unsqueeze(-1), PRIOR)
            logp = torch.log_softmax(logits, dim=-1).gather(3, acs.unsqueeze(-1))[:, :, :, 0]
            value = net.value(h2.reshape(Bs, Ts, 5, H), als)
            ratio = torch.exp(logp - lps)
            a = As.unsqueeze(-1).expand(-1, -1, 5)
            policy = -(torch.minimum(ratio * a, torch.clamp(ratio, 1 - CLIP, 1 + CLIP) * a) * als).sum() / als.sum()
            vloss = ((value - Rs) ** 2 * Vs).sum() / Vs.sum()
            probs = torch.softmax(logits, dim=-1)
            entropy = (-(probs * torch.log(probs + 1e-9)) * ms).sum() / ms.sum()
            loss = policy + VCOEF * vloss - 1e-3 * entropy
            opt.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(net.parameters(), .5)
            opt.step()
            with torch.no_grad():
                stats['approx_kl'] += float(((lps - logp) * als).sum() / als.sum()) / steps
                stats['clip'] += float((((ratio - 1).abs() > CLIP) & als).sum() / als.sum()) / steps
                stats['vloss'] += float(vloss) / steps
                stats['entropy'] += float(entropy) / steps
    assert value.shape == valid[sel].shape
    return stats


def main(max_updates):
    device = 'cuda' if torch.cuda.is_available() else 'cpu'
    RUN.mkdir(parents=True, exist_ok=True)
    net = Net(dict(np.load(RUN / 'weights' / 'current.npz'))).to(device)
    opt = torch.optim.AdamW(net.parameters(), lr=LR)
    log = open(RUN / 'train_log.jsonl', 'a')
    start = time.time()
    for u in range(1, max_updates + 1):
        while True:
            files = sorted(glob.glob(str(RUN / 'rollouts' / 'w*_*.npz')))
            if len(files) >= SHARDS_MIN:
                break
            time.sleep(5)
        files = files[:SHARDS_MAX]
        data = batch(files)
        for f in files:
            os.remove(f)
        assert np.isfinite(data['x']).all() and np.isfinite(data['val']).all()
        report = critic_report(data)
        stats = update(net, opt, data, device)
        alive = data['alive'] & data['valid'][..., None]
        dev = ((data['act'] != data['base']) & alive).sum() / max(1, alive.sum())
        out = dict(update=u, arm=ARM, feat=FEAT, tag=TAG, lr=LR, prior=PRIOR, episodes=int(len(data['outcome'])), win_rate=float(data['outcome'].mean()),
                   mean_length=float(data['length'].mean()), deviation=float(dev), minutes=round((time.time() - start) / 60, 1),
                   critic={k: v['brier'] for k, v in report.items()}, critic_base={k: v['base'] for k, v in report.items()}, **stats)
        log.write(json.dumps(out) + '\n')
        log.flush()
        print(json.dumps(out), flush=True)
        tmp = RUN / 'weights' / 'current.tmp.npz'
        np.savez(tmp, **net.export())
        os.replace(tmp, RUN / 'weights' / 'current.npz')
        if u % SNAPSHOT == 0:
            np.savez(RUN / 'weights' / ('snap_%d.npz' % u), **net.export())


if __name__ == '__main__':
    main(int(sys.argv[1]))
