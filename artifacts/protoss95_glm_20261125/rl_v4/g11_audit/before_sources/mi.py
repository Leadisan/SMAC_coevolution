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
            while (end < len(z) and active[end] and z[end] == z[start]
                   and ('option_window_id' not in ep or ep['option_window_id'][end] == ep['option_window_id'][start])):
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


def train_discriminator(model, optimizer, episodes, steps=8, batch_size=128, rng=None):
    """Perform a bounded number of discriminator-only minibatch updates.

    ``steps`` means optimizer steps per call/epoch, not passes over all segments.
    Shuffle at each traversal, including deterministic caller-supplied RNG state.
    Report predictions before/after fitting; never replace the frozen bonuses
    already used to build the current generation's PPO advantages.
    """
    if type(steps) is not int or steps < 0 or type(batch_size) is not int or batch_size < 1:
        raise ValueError('MI steps must be nonnegative and batch_size positive')
    if rng is None:
        rng = np.random.default_rng(0)
    if not isinstance(rng, np.random.Generator):
        raise TypeError('MI minibatch RNG must be numpy.random.Generator')
    with torch.no_grad():
        _, _, before = model.loss_and_bonus(episodes)
    rows, labels, _ = trajectory_segments(episodes)
    actual, seen = 0, 0
    was_training = model.training
    try:
        if rows is not None:
            p = next(model.parameters())
            if rows.shape[-1] != 2*model.input_dim or np.any((labels < 0) | (labels >= model.num_latents)):
                raise ValueError('invalid MI feature/latent schema')
            model.train()
            order, offset = rng.permutation(len(rows)), 0
            for _ in range(steps):
                if offset >= len(order):
                    order, offset = rng.permutation(len(rows)), 0
                selected = order[offset:offset+batch_size]
                offset += len(selected)
                x = torch.as_tensor(rows[selected], dtype=p.dtype, device=p.device)
                target = torch.as_tensor(labels[selected], dtype=torch.long, device=p.device)
                loss = nn.functional.cross_entropy(model.network(x), target)
                if not torch.isfinite(loss):
                    raise FloatingPointError('nonfinite trajectory discriminator loss')
                optimizer.zero_grad(set_to_none=True)
                loss.backward()
                if any(v.grad is not None and not torch.isfinite(v.grad).all() for v in model.parameters()):
                    raise FloatingPointError('nonfinite trajectory discriminator gradient')
                optimizer.step()
                actual += 1
                seen += len(selected)
            if any(not torch.isfinite(v).all() for v in model.parameters()):
                raise FloatingPointError('nonfinite trajectory discriminator weights')
    finally:
        model.train(was_training)
    with torch.no_grad():
        _, _, after = model.loss_and_bonus(episodes)
    result = dict(mi_updates=actual, mi_segment_samples=seen, mi_segments=before['mi_segments'])
    for key in ('mi_loss', 'mi_accuracy', 'mi_bonus_mean'):
        result[key+'_before'] = before[key]
        result[key+'_after'] = after[key]
        result[key] = after[key]
    return result
