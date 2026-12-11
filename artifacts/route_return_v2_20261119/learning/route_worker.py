"""PPO on multi-route decisions; use the frozen v8 critic for both arms."""
import json
from pathlib import Path
import sys

import numpy as np
import torch
from torch import nn
from torch.distributions import Categorical

torch.set_num_threads(1)


class Learner:
    def __init__(self, msg):
        torch.manual_seed(msg['seed'])
        self.base_sha = msg['base_sha256']
        self.kind = msg['kind']
        parent = torch.load(msg['base_checkpoint'], map_location='cpu', weights_only=True)
        width = parent['critic']['0.weight'].shape[1]
        self.critic = nn.Sequential(nn.Linear(width, 48), nn.Tanh(), nn.Linear(48, 1))
        self.critic.load_state_dict(parent['critic'])
        self.critic.requires_grad_(False)
        self.head = nn.Linear(msg['features'], 11)
        nn.init.zeros_(self.head.weight)
        nn.init.zeros_(self.head.bias)
        self.opt = torch.optim.Adam(self.head.parameters(), lr=.01, eps=1e-5)
        self.version = 0

    def save(self, path):
        data = dict(kind=self.kind, version=self.version, base_sha256=self.base_sha,
                    weight=self.head.weight.detach().tolist(), bias=self.head.bias.detach().tolist())
        with Path(path).open('x') as out:
            json.dump(data, out, allow_nan=False)
        torch.save(dict(residual=self.head.state_dict(), optimizer=self.opt.state_dict(),
                        version=self.version, base_sha256=self.base_sha), Path(path).with_suffix('.pt'))

    def update(self, rows, coefficient):
        def tensor(key, dtype=torch.float32):
            return torch.as_tensor(np.asarray([r[key] for r in rows]), dtype=dtype)

        self.version += 1
        eligible = tensor('trainable_competition', torch.bool)
        stats = dict(version=self.version, option_steps=len(rows), eligible_steps=int(eligible.sum()),
                     marked_reward_rows=sum(bool(r['joint_signal']) for r in rows),
                     realized_nonzero_bonus_rows=sum(bool(coefficient * r['joint_signal']) for r in rows))
        if not eligible.any():
            return dict(**stats, optimizer_steps=0, delta_l2=0.)
        with torch.no_grad():
            v = self.critic(tensor('state')).flatten()
            next_v = self.critic(tensor('next_state')).flatten()
            delta = tensor('reward') + coefficient * tensor('joint_signal') + .99 * tensor('bootstrap') * next_v - v
            adv = delta.clone()
            for i in reversed(range(len(rows) - 1)):
                if rows[i]['trace']:
                    assert (rows[i]['episode'], rows[i]['invocation'], rows[i]['env_step'] + 1) == (
                        rows[i + 1]['episode'], rows[i + 1]['invocation'], rows[i + 1]['env_step'])
                    adv[i] += .99 * .95 * adv[i + 1]
            adv = adv[eligible]
            if len(adv) > 1 and adv.std(unbiased=False) > 1e-6:
                adv = (adv - adv.mean()) / (adv.std(unbiased=False) + 1e-6)
        features = tensor('route_features')[eligible]
        prior_logits = tensor('route_prior_logits')[eligible]
        mask = tensor('mask', torch.bool)[eligible]
        action = tensor('action', torch.long)[eligible]
        old_logp = tensor('logp')[eligible]

        def distribution():
            return Categorical(logits=(prior_logits + self.head(features)).masked_fill(~mask, -1e9))

        with torch.no_grad():
            initial = torch.cat([p.flatten() for p in self.head.parameters()]).clone()
            err = float((distribution().log_prob(action) - old_logp).abs().max())
            assert err < 1e-4, err
        for _ in range(6):
            dist = distribution()
            ratio = torch.exp(dist.log_prob(action) - old_logp)
            pg = -torch.minimum(ratio * adv, ratio.clamp(.8, 1.2) * adv).mean()
            loss = pg - .01 * dist.entropy().mean()
            self.opt.zero_grad()
            loss.backward()
            nn.utils.clip_grad_norm_(self.head.parameters(), .5, error_if_nonfinite=True)
            self.opt.step()
        with torch.no_grad():
            difference = torch.cat([p.flatten() for p in self.head.parameters()]) - initial
            step = float(torch.linalg.vector_norm(difference))
        return dict(**stats, optimizer_steps=6, delta_l2=step, old_logp_error=err, pg=float(pg.detach()))


def main():
    for line in sys.stdin:
        msg = json.loads(line)
        if msg['op'] == 'init':
            learner = Learner(msg)
            result = dict(version=0)
        elif msg['op'] == 'update':
            rows = [json.loads(s) for s in Path(msg['batch']).read_text().splitlines()]
            result = learner.update(rows, msg['coefficient'])
        else:
            raise ValueError(msg['op'])
        learner.save(msg['path'])
        print(json.dumps(result, allow_nan=False), flush=True)


if __name__ == '__main__':
    main()
