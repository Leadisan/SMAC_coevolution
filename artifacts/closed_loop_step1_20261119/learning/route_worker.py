"""Fit only the route residual head. Frozen critic computes old-policy GAE."""
import json
import sys
from pathlib import Path
import numpy as np
import torch
from torch import nn
from torch.distributions import Categorical

torch.set_num_threads(1)


class Learner:
    def __init__(self, msg):
        torch.manual_seed(msg['seed'])
        parent = torch.load(msg['base_checkpoint'], map_location='cpu', weights_only=True)
        assert parent['version'] == 8
        self.base_sha = msg['base_sha256']
        width = parent['critic']['0.weight'].shape[1]
        self.critic = nn.Sequential(nn.Linear(width,48),nn.Tanh(),nn.Linear(48,1))
        self.critic.load_state_dict(parent['critic'])
        self.critic.requires_grad_(False)
        self.head = nn.Linear(36,12)
        nn.init.zeros_(self.head.weight)
        nn.init.zeros_(self.head.bias)
        self.opt = torch.optim.Adam(self.head.parameters(), lr=.01, eps=1e-5)
        self.version = 0

    def save(self, path):
        data = dict(kind="stalker_route_residual",version=self.version, base_sha256=self.base_sha,
                    weight=self.head.weight.detach().tolist(), bias=self.head.bias.detach().tolist())
        with Path(path).open('x') as out:
            json.dump(data, out, allow_nan=False)
        torch.save(dict(residual=self.head.state_dict(), optimizer=self.opt.state_dict(),
                        version=self.version,base_sha256=self.base_sha),Path(path).with_suffix('.pt'))

    def update(self, rows, coefficient):
        def tensor(key,dtype=torch.float32):
            return torch.as_tensor(np.asarray([r[key] for r in rows]),dtype=dtype)
        active = tensor('route_eligible',torch.bool)
        stats = dict(option_steps=len(rows),eligible_steps=int(active.sum()),auxiliary_coefficient=coefficient)
        self.version += 1
        if not active.any():
            return dict(**stats,version=self.version,optimizer_steps=0,delta_l2=0.,
                        reason='no eligible native owner decision',eligible_lower_chosen=0)
        with torch.no_grad():
            v = self.critic(tensor('state')).flatten()
            v_next = self.critic(tensor('next_state')).flatten()
            delta = tensor('reward') + .99*tensor('bootstrap')*v_next-v
            adv = delta.clone()
            for i in reversed(range(len(rows)-1)):
                if rows[i]['trace']:
                    assert (rows[i]['episode'],rows[i]['invocation'],rows[i]['env_step']+1) == (
                        rows[i+1]['episode'],rows[i+1]['invocation'],rows[i+1]['env_step'])
                    adv[i] += .99*.95*adv[i+1]
            adv = adv[active]
            if len(adv)>1 and adv.std(unbiased=False)>1e-6:
                adv = (adv-adv.mean())/(adv.std(unbiased=False)+1e-6)
        h = tensor('route_features')[active]
        raw = tensor('base_logits')[active]
        mask = tensor('mask',torch.bool)[active]
        lower = tensor('lower_mask',torch.bool)[active]
        action = tensor('action',torch.long)[active]
        oldlp = tensor('logp')[active]
        assert lower.any(dim=1).all() and not (lower & ~mask).any()
        target_mask = lower.to(raw.dtype)
        def distribution():
            residual = self.head(h)
            logits = raw + residual[:,:11] + target_mask*residual[:,11:]
            return Categorical(logits=logits.masked_fill(~mask,-1e9))
        with torch.no_grad():
            previous = self.head.weight.flatten().clone()
            previous_bias = self.head.bias.clone()
            dist = distribution()
            error = float((dist.log_prob(action)-oldlp).abs().max())
            assert error < 1e-4, error
            initial_prob = float((dist.probs*lower).sum(1).mean())
        for epoch in range(6):
            dist = distribution()
            ratio = torch.exp(dist.log_prob(action)-oldlp)
            pg = -torch.minimum(ratio*adv,ratio.clamp(.8,1.2)*adv).mean()
            ce = -torch.logsumexp(dist.logits.masked_fill(~lower,-torch.inf),dim=1).mean()
            loss = pg-.01*dist.entropy().mean() + coefficient*ce
            self.opt.zero_grad()
            loss.backward()
            nn.utils.clip_grad_norm_(self.head.parameters(),.5,error_if_nonfinite=True)
            self.opt.step()
        with torch.no_grad():
            step = torch.linalg.vector_norm(torch.cat((self.head.weight.flatten()-previous,self.head.bias-previous_bias)))
            final_prob = float((distribution().probs*lower).sum(1).mean())
        return dict(**stats,version=self.version,optimizer_steps=6,delta_l2=float(step),
                    old_logp_error=error,eligible_lower_chosen=int(lower.gather(1,action[:,None]).sum()),
                    mean_lower_prob_before=initial_prob, mean_lower_prob_after=final_prob,
                    pg=float(pg.detach()),aux_ce=float(ce.detach()))


def main():
    learner = None
    for line in sys.stdin:
        msg = json.loads(line)
        if msg['op']=='init':
            learner = Learner(msg)
            learner.save(msg['path'])
            result = dict(version=0)
        elif msg['op']=='update':
            rows = [json.loads(s) for s in Path(msg['batch']).read_text().splitlines()]
            result = learner.update(rows,msg['coefficient'])
            learner.save(msg['path'])
        else:
            raise ValueError(msg['op'])
        print(json.dumps(result,allow_nan=False),flush=True)

if __name__=='__main__':
    main()
