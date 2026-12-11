"""Learner-only centralized value fitting, isolated from actor tensor batches.

Callers retain public-policy replay, reward construction and GAE ownership. This
module accepts a separately padded native-state batch and never calls an actor,
portable NumPy policy, reward sandbox or environment.
"""
from dataclasses import asdict
import math
import numpy as np
import torch
from .model import CTDEConfig, CTDECritic


def validate_episodes(episodes, num_latents=None):
    if not episodes:
        raise ValueError('CTDE requires at least one complete training episode')
    dimension = None
    for ep in episodes:
        if 'ctde_state' not in ep:
            raise ValueError('ctde_state is required for every CTDE training episode')
        state = np.asarray(ep['ctde_state'])
        valid = np.asarray(ep['valid'])
        if (valid.dtype != bool or valid.ndim != 1 or not len(valid) or not valid.all()
                or state.ndim != 2 or state.shape[0] != len(valid) or state.shape[1] < 1
                or state.dtype != np.float32 or not np.isfinite(state).all()):
            raise ValueError('CTDE shards require finite float32 [T,D] and complete valid steps')
        if dimension is not None and state.shape[1] != dimension:
            raise ValueError('mixed CTDE native-state dimensions are not allowed')
        dimension = state.shape[1]
        if num_latents:
            latent = np.asarray(ep.get('latent_z'))
            if (latent.shape != valid.shape or latent.dtype.kind not in 'iu'
                    or np.any(latent < 0) or np.any(latent >= num_latents)):
                raise ValueError('CTDE requires the actual per-step latent IDs')
    return dimension


def ctde_batch(episodes, device='cpu', target_key=None, old_value_key=None):
    dimension = validate_episodes(episodes)
    batch, length = len(episodes), max(len(ep['valid']) for ep in episodes)
    state = np.zeros((batch, length, dimension), np.float32)
    valid = np.zeros((batch, length), bool)
    reset = np.zeros((batch, length), bool)
    latent = np.full((batch, length), -1, np.int64)
    targets = np.zeros((batch, length), np.float32) if target_key else None
    old = np.zeros((batch, length), np.float32) if old_value_key else None
    for i, ep in enumerate(episodes):
        n = len(ep['valid'])
        state[i, :n], valid[i, :n], reset[i, 0] = ep['ctde_state'], True, True
        if 'latent_z' in ep:
            z = np.asarray(ep['latent_z'])
            if z.shape != (n,) or z.dtype.kind not in 'iu':
                raise ValueError('malformed CTDE latent sequence')
            latent[i, :n] = z
        # The per-unit actor reset is not a whole-team episode reset. Complete
        # shards begin at t=0, so only explicit episode_reset can add boundaries.
        if 'episode_reset' in ep:
            boundary = np.asarray(ep['episode_reset'])
            if boundary.shape != (n,) or boundary.dtype != bool:
                raise ValueError('malformed CTDE episode reset')
            reset[i, :n] |= boundary
        for name, out in ((target_key, targets), (old_value_key, old)):
            if name:
                value = np.asarray(ep[name])
                if value.shape != (n,) or not np.isfinite(value).all():
                    raise ValueError('invalid CTDE value sequence: ' + name)
                out[i, :n] = value
    result = dict(ctde_state=torch.as_tensor(state, device=device),
                  valid=torch.as_tensor(valid, device=device),
                  reset=torch.as_tensor(reset, device=device),
                  latent_z=torch.as_tensor(latent, device=device))
    if targets is not None:
        result['targets'] = torch.as_tensor(targets, device=device)
    if old is not None:
        result['old_values'] = torch.as_tensor(old, device=device)
    return result


def prepare_critic(saved, episodes, *, num_latents, hidden_dim=128, lr=3e-4,
                   device='cpu', seed=0):
    dimension = validate_episodes(episodes, num_latents)
    if not math.isfinite(lr) or lr <= 0:
        raise ValueError('CTDE learning rate must be finite and positive')
    keys = ('ctde_critic_state', 'ctde_critic_optimizer', 'ctde_critic_config')
    exists = [key in saved for key in keys]
    if any(exists) and not all(exists):
        raise ValueError('incomplete CTDE checkpoint; state, optimizer and config are atomic')
    resumed = all(exists)
    config = (CTDEConfig(**saved['ctde_critic_config']) if resumed
              else CTDEConfig(dimension, hidden_dim, num_latents))
    if config.state_dim != dimension or config.num_latents != num_latents:
        raise ValueError('CTDE checkpoint native-state/latent schema mismatch')
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(seed)
        critic = CTDECritic(config).to(device)
    optimizer = torch.optim.Adam(critic.parameters(), lr=lr)
    if resumed:
        critic.load_state_dict(saved['ctde_critic_state'], strict=True)
        if any(not torch.isfinite(p).all() for p in critic.parameters()):
            raise ValueError('nonfinite CTDE checkpoint parameters')
        optimizer.load_state_dict(saved['ctde_critic_optimizer'])
        for group in optimizer.param_groups:
            group['lr'] = lr
    return critic, optimizer, resumed


def _forward(critic, batch):
    return critic(batch['ctde_state'], batch['valid'], batch['reset'], batch['latent_z'])['values']


def predict_values(critic, episodes, batch_size=4):
    if type(batch_size) is not int or batch_size < 1:
        raise ValueError('CTDE batch_size must be positive')
    validate_episodes(episodes, critic.config.num_latents)
    device = next(critic.parameters()).device
    result = []
    training = critic.training
    critic.eval()
    try:
        with torch.no_grad():
            for start in range(0, len(episodes), batch_size):
                group = episodes[start:start+batch_size]
                values = _forward(critic, ctde_batch(group, device)).cpu().numpy()
                if not np.isfinite(values).all():
                    raise FloatingPointError('CTDE produced nonfinite values')
                result.extend(values[i, :len(ep['valid'])].copy() for i, ep in enumerate(group))
    finally:
        critic.train(training)
    return result


def explained_variance(target, predicted):
    target = np.asarray(target, np.float64)
    predicted = np.asarray(predicted, np.float64)
    if target.shape != predicted.shape or not target.size or not np.isfinite(target).all() or not np.isfinite(predicted).all():
        raise ValueError('explained variance needs finite aligned nonempty targets and predictions')
    variance = float(np.var(target))
    # Undefined on a constant target: report null, not fictitious perfect value.
    return None if variance <= 1e-12 else float(1. - np.var(target-predicted)/variance)


def value_metrics(critic, episodes, target_key='returns', batch_size=4):
    predictions = predict_values(critic, episodes, batch_size)
    target = []
    for ep in episodes:
        values = np.asarray(ep[target_key])
        if values.shape != np.asarray(ep['valid']).shape or not np.isfinite(values).all():
            raise ValueError('invalid CTDE metric targets')
        target.append(values)
    target, predicted = np.concatenate(target), np.concatenate(predictions)
    return dict(ctde_value_mse=float(np.mean((target.astype(np.float64)-predicted)**2)),
                ctde_explained_variance=explained_variance(target, predicted),
                valid_steps=int(len(target)))


def update(critic, optimizer, batch, value_clip=None, max_grad=.5):
    if value_clip is not None and (not math.isfinite(value_clip) or value_clip <= 0):
        raise ValueError('CTDE value_clip must be finite and positive or None')
    if not math.isfinite(max_grad) or max_grad <= 0:
        raise ValueError('CTDE gradient clipping limit must be finite and positive')
    valid = batch['valid']
    if not valid.any() or 'targets' not in batch or not torch.isfinite(batch['targets'][valid]).all():
        raise ValueError('CTDE value update requires valid finite targets')
    predicted = _forward(critic, batch)
    target = batch['targets']
    errors = (predicted - target).square()
    if value_clip is not None:
        if 'old_values' not in batch or not torch.isfinite(batch['old_values'][valid]).all():
            raise ValueError('CTDE value clipping requires frozen old values')
        old = batch['old_values'].detach()
        clipped = old + (predicted - old).clamp(-value_clip, value_clip)
        errors = torch.maximum(errors, (clipped-target).square())
    loss = errors[valid].mean()
    if not torch.isfinite(loss):
        raise FloatingPointError('nonfinite CTDE value loss')
    optimizer.zero_grad(set_to_none=True)
    loss.backward()
    grad_norm = torch.nn.utils.clip_grad_norm_(critic.parameters(), max_grad, error_if_nonfinite=True)
    optimizer.step()
    return dict(ctde_value_loss=float(loss.detach()), ctde_grad_norm=float(grad_norm),
                ctde_valid_steps=int(valid.sum()))


def warmup(critic, optimizer, episodes, epochs=3, batch_size=4,
           target_key='ctde_warmup_returns', seed=0, max_grad=.5):
    if type(epochs) is not int or epochs < 0 or type(batch_size) is not int or batch_size < 1:
        raise ValueError('CTDE warmup requires nonnegative epochs and positive batch_size')
    before = value_metrics(critic, episodes, target_key, batch_size)
    generator = np.random.default_rng(seed)
    device = next(critic.parameters()).device
    history = []
    for _ in range(epochs):
        order = generator.permutation(len(episodes))
        for start in range(0, len(order), batch_size):
            group = [episodes[i] for i in order[start:start+batch_size]]
            history.append(update(critic, optimizer, ctde_batch(group, device, target_key=target_key),
                                  max_grad=max_grad))
    return dict(epochs=epochs, steps=len(history), before=before,
                after=value_metrics(critic, episodes, target_key, batch_size))


def checkpoint_extra(critic, optimizer):
    return dict(ctde_critic_state=critic.state_dict(),
                ctde_critic_optimizer=optimizer.state_dict(),
                ctde_critic_config=asdict(critic.config))
