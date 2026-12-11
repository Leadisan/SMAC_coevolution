"""PyTorch learner called by a persistent JSON-line RPC from the Python 3.10 simulator."""
import json
import sys
from pathlib import Path
import numpy as np
import torch
from torch import nn
from torch.distributions import Categorical
from policy import HIDDEN, save_json
from torch.nn.utils import clip_grad_norm_

class Actor(nn.Module):
    def __init__(self, size):
        super().__init__()
        self.rnn = nn.RNNCell(size,HIDDEN)
        self.head = nn.Linear(HIDDEN,11)
        nn.init.orthogonal_(self.head.weight,gain=.02)
        nn.init.zeros_(self.head.bias)

    def forward(self,x,h):
        h = self.rnn(x,h)
        return self.head(h),h

class Learner:
    def __init__(self,obs_size,state_size,seed):
        torch.manual_seed(seed)
        torch.set_num_threads(1)
        self.actor = Actor(obs_size)
        self.critic = nn.Sequential(nn.Linear(state_size,48),nn.Tanh(),nn.Linear(48,1))
        self.params = list(self.actor.parameters())+list(self.critic.parameters())
        self.opt = torch.optim.Adam(self.params,lr=.002,eps=1e-5)
        self.version = 0

    def flat_actor(self):
        return torch.cat([p.detach().flatten() for p in self.actor.parameters()]).clone()

    def save(self,path):
        path = Path(path)
        torch.save(dict(actor=self.actor.state_dict(),critic=self.critic.state_dict(),
                        optimizer=self.opt.state_dict(),version=self.version),path.with_suffix('.pt'))
        save_json(path,dict(version=self.version,state={
            k:v.detach().tolist() for k,v in self.actor.state_dict().items()}))

    def resume(self, path):
        checkpoint = torch.load(path, map_location='cpu', weights_only=True)
        self.actor.load_state_dict(checkpoint['actor'])
        self.critic.load_state_dict(checkpoint['critic'])
        self.opt.load_state_dict(checkpoint['optimizer'])
        self.version = checkpoint['version']
        steps = {int(state['step']) for state in self.opt.state.values()}
        if self.version != 8 or steps != {48}:
            raise ValueError('Expected guided v8 with 48 Adam steps on all parameters')

    def update(self,records,coefficient):
        def tensor(key,dtype=torch.float32):
            return torch.as_tensor(np.array([r[key] for r in records]),dtype=dtype)
        obs,state,nxt = tensor('obs'),tensor('state'),tensor('next_state')
        masks,actions = tensor('mask',torch.bool),tensor('action',torch.long)
        oldlp,hidden,reward,trace,boot = (tensor(key) for key in ('logp','hidden','reward','trace','bootstrap'))
        eligible = tensor('return_eligible',torch.bool)
        target_actions = tensor('bound_action',torch.long)
        if not bool(masks[eligible,target_actions[eligible]].all()):
            raise ValueError('Auxiliary targets outside legal action set')
        with torch.no_grad():
            replay,_ = self.actor(obs,hidden)
            d = Categorical(logits=replay.masked_fill(~masks,-1e9))
            old_error = float((d.log_prob(actions)-oldlp).abs().max())
            if old_error > 1e-4:
                raise ValueError(f'Collection vs replay logprob mismatch {old_error}')
            oldv = self.critic(state)[:,0]
            delta = reward+.99*boot*self.critic(nxt)[:,0]-oldv
            adv = torch.zeros_like(delta)
            for i in reversed(range(len(records))):
                adv[i] = delta[i]+(.99*.95*trace[i]*adv[i+1] if i+1<len(records) else 0)
            returns = adv+oldv
            advantages = (adv-adv.mean())/(adv.std(unbiased=False)+1e-6)
        groups = []
        for i,r in enumerate(records):
            if i==0 or r['new_segment']:
                groups.append([])
            groups[-1].append(i)
        if any(len(g)>4 for g in groups):
            raise ValueError('Option exceeded frozen horizon')
        index = torch.tensor([g+[g[-1]]*(4-len(g)) for g in groups]).T
        valid = torch.tensor([[t<len(g) for g in groups] for t in range(4)])
        before = self.flat_actor()
        losses, auxiliary_losses = [], []
        for _epoch in range(6):
            h = hidden[index[0]]
            logps,entropies,target_logps = [],[],[]
            for ids in index:
                logits,h = self.actor(obs[ids],h)
                d = Categorical(logits=logits.masked_fill(~masks[ids],-1e9))
                logps.append(d.log_prob(actions[ids]))
                entropies.append(d.entropy())
                target_logps.append(d.log_prob(target_actions[ids]))
            logp = torch.stack(logps)[valid]
            entropy = torch.stack(entropies)[valid]
            ids = index[valid]
            ratio = torch.exp(logp-oldlp[ids])
            pg = -torch.minimum(ratio*advantages[ids],ratio.clamp(.8,1.2)*advantages[ids]).mean()
            vs = self.critic(state)[:,0]
            clipped = oldv+(vs-oldv).clamp(-.2,.2)
            value_loss = .5*torch.maximum((vs-returns).square(),(clipped-returns).square()).mean()
            loss = pg+.5*value_loss-.01*entropy.mean()
            if eligible.any():
                return_loss = -torch.stack(target_logps)[valid][eligible[ids]].mean()
                auxiliary_losses.append(float(return_loss.detach()))
                if coefficient:
                    loss = loss + coefficient * return_loss
            self.opt.zero_grad()
            loss.backward()
            clip_grad_norm_(self.params,.5,error_if_nonfinite=True)
            self.opt.step()
            losses.append(float(loss.detach()))
        step = float(torch.linalg.vector_norm(self.flat_actor()-before))
        assert step>0
        self.version+=1
        return dict(version=self.version,option_steps=len(records),segments=len(groups),actor_delta_l2=step,
                    old_logp_error=old_error,optimizer_steps=len(losses),mean_loss=sum(losses)/len(losses),
                    auxiliary_coefficient=coefficient,eligible_steps=int(eligible.sum()),
                    eligible_bound_chosen=int((actions[eligible]==target_actions[eligible]).sum()),
                    auxiliary_loss_mean=(sum(auxiliary_losses)/len(auxiliary_losses) if auxiliary_losses else None))

def main():
    learner = None
    for line in sys.stdin:
        msg = json.loads(line)
        if msg['op']=='resume':
            checkpoint = torch.load(msg['path'],map_location='cpu',weights_only=True)
            learner = Learner(checkpoint['actor']['rnn.weight_ih'].shape[1],
                              checkpoint['critic']['0.weight'].shape[1],msg['seed'])
            learner.resume(msg['path'])
            result = dict(version=learner.version,optimizer_steps=48)
        elif msg['op']=='update':
            records = [json.loads(s) for s in Path(msg['rollout']).read_text().splitlines()]
            result = learner.update(records,msg['coefficient'])
            learner.save(msg['path'])
        else:
            raise ValueError('Unknown learner command')
        print(json.dumps(result,allow_nan=False),flush=True)

if __name__ == '__main__':
    main()
