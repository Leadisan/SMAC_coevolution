"""Optional trajectory distinguishability regularizer, not original DIAYN.

No discriminator is needed/constructed for mi_coef=0. Training sees segment
changes in public relative geometry, not wins, HP, policy labels or initial
positions/rosters. A segment ends at a latent switch or control interruption.
"""
import math
import numpy as np
import torch
from torch import nn
from .rnd import public_relative_features


def trajectory_segments(episodes):
    rows, labels, locations = [], [], []
    for e, ep in enumerate(episodes):
        features = public_relative_features(ep)
        z = np.asarray(ep['latent_z'], np.int64)
        valid = np.asarray(ep['valid'], bool)
        active = np.asarray(ep['control_mask'], bool).any(-1) & valid & (z >= 0)
        if features.ndim != 2 or z.shape != active.shape:
            raise ValueError('MI expects whole episodes with latent_z[T]')
        start = 0
        while start < len(z):
            if not active[start]:
                start += 1
                continue
            end = start+1
            while end < len(z) and active[end] and z[end] == z[start]:
                end += 1
            # Single-frame segments reveal no trajectory behavior; omit them.
            if end-start >= 2:
                delta = np.diff(features[start:end], axis=0)
                rows.append(np.concatenate((delta.mean(0), np.abs(delta).mean(0))))
                labels.append(int(z[start]))
                locations.append((e, start, end))
            start = end
    if not rows:
        return None, np.empty(0, np.int64), []
    return np.asarray(rows, np.float32), np.asarray(labels, np.int64), locations


class TrajectoryDiscriminator(nn.Module):
    def __init__(self, input_dim, num_latents, hidden_dim=64, seed=0):
        super().__init__()
        if input_dim < 1 or num_latents < 2:
            raise ValueError('MI requires at least two latent skills')
        self.input_dim, self.num_latents = int(input_dim), int(num_latents)
        with torch.random.fork_rng(devices=[]):
            torch.manual_seed(seed)
            self.network = nn.Sequential(nn.Linear(2*input_dim, hidden_dim), nn.Tanh(),
                                         nn.Linear(hidden_dim, num_latents))

    def loss_and_bonus(self, episodes):
        rows, labels, locations = trajectory_segments(episodes)
        bonuses = [np.zeros(len(ep['valid']), np.float32) for ep in episodes]
        p = next(self.parameters())
        if rows is None:
            return p.sum()*0., bonuses, dict(mi_loss=0., mi_accuracy=0., mi_segments=0,mi_bonus_mean=0.)
        if rows.shape[-1] != 2*self.input_dim or np.any(labels >= self.num_latents):
            raise ValueError('invalid MI feature/latent schema')
        logits = self.network(torch.as_tensor(rows, dtype=p.dtype, device=p.device))
        label = torch.as_tensor(labels, dtype=torch.long, device=p.device)
        logp = torch.log_softmax(logits, -1)
        loss = -logp.gather(-1, label[:, None]).mean()
        reward = (logp.gather(-1, label[:, None]).squeeze(-1) + math.log(self.num_latents)).detach()
        # A segment earns one MI score, not an artificial length multiplier.
        for value, (e, start, end) in zip(reward.cpu().numpy(), locations):
            bonuses[e][start:end] = value/(end-start)
        active_rewards=np.concatenate([bonus[np.asarray(ep['control_mask'],bool).any(-1)&np.asarray(ep['valid'],bool)]
                                       for bonus,ep in zip(bonuses,episodes)])
        return loss, bonuses, dict(mi_loss=float(loss.detach()),
                                  mi_accuracy=float((logits.argmax(-1)==label).float().mean()),
                                  mi_segments=len(locations),mi_bonus_mean=float(active_rewards.mean()) if len(active_rewards) else 0.)
