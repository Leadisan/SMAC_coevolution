"""One on-policy PPO generation from frozen-policy, complete recurrent episode shards."""
import argparse
import json
from pathlib import Path

if __package__:
    from .paths import configure_runtime, output_path
else:
    from paths import configure_runtime, output_path

configure_runtime()
if __package__:
    from .learning_extensions import add_terminal_hp, blend_group_baseline
else:
    from learning_extensions import add_terminal_hp, blend_group_baseline

import numpy as np
import torch
import torch.nn.functional as F

if __package__:
    from .data import (PPO_KEYS, read_inputs, content_hash, describe_dataset, discover_shards,
                       load_checkpoint, save_checkpoint, shard_files, tensor_batch, validate_actions)
else:
    from data import (PPO_KEYS, read_inputs, content_hash, describe_dataset, discover_shards,
                      load_checkpoint, save_checkpoint, shard_files, tensor_batch, validate_actions)


def gae(rewards, values, terminated, truncated, bootstrap, gamma, lam):
    """Compute win returns along the *game* clock, across option handovers and deaths."""
    n = len(rewards)
    if n == 0 or any(np.shape(x) != (n,) for x in (rewards, values, terminated, truncated)):
        raise ValueError('expected a nonempty vector per input')
    end = terminated | truncated
    if (terminated & truncated).any() or end[:-1].any() or not end[-1]:
        raise ValueError('expected exactly one final terminal or truncation')
    if not (0 <= gamma <= 1 and 0 <= lam <= 1) or not np.isfinite(bootstrap):
        raise ValueError('invalid GAE parameters')
    next_value = 0. if terminated[-1] else float(bootstrap)
    tail = 0.
    advantage = np.empty(n, dtype=np.float32)
    for t in reversed(range(n)):
        tail = float(rewards[t]) + gamma * next_value - float(values[t]) + gamma * lam * tail
        advantage[t] = tail
        next_value = float(values[t])
    return advantage, advantage + values


def primitive_log_probs(out, batch):
    """Apply the recorded contract intersection only at the action distribution."""
    legal = batch.get('effective_legal', batch['legal'])
    logits = out['logits'].masked_fill(~legal, -1e9)
    return F.log_softmax(logits, dim=-1)


def selected_policy_kl(out, reference, batch):
    """KL(current || frozen reference) on the primitive and stop heads used that beat."""
    current = primitive_log_probs(out, batch)
    old = primitive_log_probs(reference, batch).detach()
    unit_kl = (current.exp() * (current - old)).sum(-1)
    stop = out['termination_logits']
    old_stop = reference['termination_logits'].detach()
    # The two outcomes are 'handover' and 'continue' respectively.
    stop_kl = (torch.sigmoid(stop) * (F.logsigmoid(stop) - F.logsigmoid(old_stop)) +
               torch.sigmoid(-stop) * (F.logsigmoid(-stop) - F.logsigmoid(-old_stop)))
    control = batch['control_mask'] & batch['valid'].unsqueeze(-1)
    term = batch['termination_mask'] & batch['valid']
    return torch.where(control, unit_kl, 0.).sum(-1) + torch.where(term, stop_kl, 0.)


def joint_statistics(out, batch):
    """The optional stop draw and exactly the primitive actions actually sampled by the learner."""
    control = batch['control_mask'].bool() & batch['valid'].unsqueeze(-1)
    term = batch['termination_mask'].bool() & batch['valid']
    primitive = primitive_log_probs(out, batch)
    chosen = primitive.gather(-1, batch['actions'].long().unsqueeze(-1)).squeeze(-1)
    unit_entropy = -(primitive.exp() * primitive).sum(-1)
    stop = out['termination_logits']
    choice = batch['termination_action'].to(stop.dtype)
    stop_logp = -F.binary_cross_entropy_with_logits(stop, choice, reduction='none')
    stop_entropy = F.softplus(-stop.abs()) + stop.abs() * torch.sigmoid(-stop.abs())
    logp = torch.where(control, chosen, 0.).sum(-1) + torch.where(term, stop_logp, 0.)
    entropy = torch.where(control, unit_entropy, 0.).sum(-1) + torch.where(term, stop_entropy, 0.)
    return logp, entropy, control.any(-1) | term


def load_rollout(item, expected_hash, gamma, lam, terminal_hp_coef=0.):
    with np.load(item.path, allow_pickle=False) as d:
        meta = json.loads(str(d['metadata_json'].item()))
        if str(d['model_sha256'].item()) != expected_hash or meta['model_sha256'] != expected_hash:
            raise ValueError(f'on-policy rollout/checkpoint hash mismatch: {item.path}')
        if meta.get('sampling') != 'categorical_temperature_1':
            raise ValueError('PPO requires stochastic temperature-1 rollouts')
        ep = read_inputs(d)
        ep.update({k: d[k] for k in PPO_KEYS})
        ep['effective_legal'] = d['effective_legal'] if 'effective_legal' in d else ep['legal']
        if meta['mode'] == 'combat_after_muster':
            if 'combat_started' not in d or 'g_phase' not in d:
                raise ValueError('combat_after_muster requires recorded G phase and takeover flag')
            ep['combat_started'] = d['combat_started']
            phase = d['g_phase']
        bootstrap = float(d['bootstrap_value'].item())
        base = d['base_action']
    validate_actions(ep, 'actions')
    t = len(ep['valid'])
    if any(ep[k].shape != (t,) for k in ('old_log_prob', 'old_values', 'rewards', 'terminated',
                                           'truncated', 'termination_action', 'termination_mask')):
        raise ValueError('expected one scalar per step')
    if any(ep[k].dtype != bool for k in ('valid', 'alive', 'control_mask', 'terminated', 'truncated', 'termination_mask')):
        raise ValueError('invalid mask dtype')
    if any(not np.isfinite(ep[k]).all() for k in ('old_log_prob','old_values','rewards')):
        raise ValueError('non-finite rollout estimates')
    control, mask, action = ep['control_mask'], ep['termination_mask'], ep['termination_action']
    if control.shape != (t,5) or np.any(control & ~ep['alive']) or not np.isin(action, (0,1)).all():
        raise ValueError('invalid controlled slots or termination decisions')
    effective = ep['effective_legal']
    if effective.dtype != bool or effective.shape != ep['legal'].shape or (effective & ~ep['legal']).any():
        raise ValueError('effective_legal must be a subset of the native legal mask')
    if np.any(control & ~effective.any(-1)):
        raise ValueError('empty contract intersection for a controlled unit')
    allowed = np.take_along_axis(effective, ep['actions'][..., None], axis=-1).squeeze(-1)
    if np.any(control & ~allowed):
        raise ValueError('sampled primitive action is outside its contract')
    if np.any(action.astype(bool) & ~mask) or np.any(action.astype(bool) & control.any(-1)):
        raise ValueError('a handover cannot emit primitive actions or occur without a termination decision')
    if meta['mode'] == 'full_team':
        if mask.any() or np.any(control != ep['alive']):
            raise ValueError('full_team must sample all live units and issue no termination decisions')
    elif meta['mode'] == 'combat_after_muster':
        combat = ep['combat_started']
        if (combat.shape != (t,) or combat.dtype != bool or phase.shape != (t,)
                or not np.isin(phase, ('start','muster','combat')).all()
                or not np.array_equal(combat, np.maximum.accumulate(phase == 'combat'))):
            raise ValueError('combat takeover must follow G phase and remain active')
        if mask.any() or np.any(control != (ep['alive'] & combat[:,None])):
            raise ValueError('combat_after_muster controls exactly all live units after muster')
        if np.any(base[~control] != ep['actions'][~control]):
            raise ValueError('muster commands must execute G exactly')
        first = int(np.flatnonzero(combat)[0]) if combat.any() else None
        # A collector cutoff can observe the transition at the bootstrap frame.
        if meta.get('combat_start_step') not in (first, t if not combat.any() else first):
            raise ValueError('combat start metadata disagrees with the recorded phase')
    elif meta['mode'] == 'pair_option':
        roles = ep['roles']
        bound = np.isin(roles, (1, 2))
        present = bound.any(-1)
        if (np.any((roles == 1).sum(-1) != present) or np.any((roles == 2).sum(-1) != present)
                or np.any(mask & ~present) or np.any(bound & ~ep['alive'])):
            raise ValueError('a live, uniquely assigned A/B pair is required for option decisions')
        if np.any(bound & ~effective.any(-1)):
            raise ValueError('empty contract intersection requires release before an option decision')
        if np.any(control != (bound & ~action.astype(bool)[:, None])):
            raise ValueError('pair actions must be issued only by the bound roles before handover')
        if np.any(base[~control] != ep['actions'][~control]):
            raise ValueError('uncontrolled units must execute G')
    else:
        raise ValueError('unknown rollout mode')
    reward = ep['rewards']
    if reward[:-1].any() or reward[-1] != float(meta['outcome'] == 'win') or (reward[-1] and not ep['terminated'][-1]):
        raise ValueError('expected only terminal win=1, otherwise zero')
    if ep['terminated'][-1] and bootstrap != 0.:
        raise ValueError('terminal episode must have zero bootstrap')
    ep['rewards'] = reward = add_terminal_hp(reward, ep['terminated'], meta, terminal_hp_coef)
    ep['advantage'], ep['returns'] = gae(reward, ep['old_values'], ep['terminated'], ep['truncated'], bootstrap, gamma, lam)
    return ep, meta


@torch.no_grad()
def replay_check(model, episodes, batch_size, device, tolerance=1e-4):
    model.eval()
    logp_error = value_error = 0.
    for start in range(0, len(episodes), batch_size):
        batch = tensor_batch(episodes[start:start+batch_size], device)
        out = model(batch)
        logp, _, _ = joint_statistics(out, batch)
        for pred in (logp, out['values']):
            if pred.shape != batch['valid'].shape or not torch.isfinite(pred).all():
                raise ValueError('non-finite or malformed replay prediction')
        v = batch['valid']
        logp_error = max(logp_error, float((logp[v] - batch['old_log_prob'][v]).abs().max()))
        value_error = max(value_error, float((out['values'][v] - batch['old_values'][v]).abs().max()))
    if max(logp_error, value_error) > tolerance:
        raise ValueError(f'old-policy replay disagreement: joint_logp={logp_error}, value={value_error}, tolerance={tolerance}')
    return dict(max_joint_logp_error=logp_error, max_value_error=value_error)


def normalize_policy_advantages(episodes):
    selected = [ep['advantage'][ep['control_mask'].any(-1) | ep['termination_mask']] for ep in episodes]
    all_values = np.concatenate(selected)
    mu, sigma = (float(all_values.mean()), float(all_values.std())) if len(all_values) else (0.,0.)
    for ep in episodes:
        ep['policy_advantage'] = ((ep['advantage'] - mu) / sigma if sigma > 1e-8 else ep['advantage'].copy())
    return len(all_values)


def update_minibatch(model, optimizer, batch, clip, entropy_coef, value_coef, max_grad, ref_model=None, kl_coef=0.):
    model.train()
    out = model(batch)
    logp, entropy, active = joint_statistics(out, batch)
    zero = batch['returns'].new_zeros(())
    policy = ent = approx_kl = fraction = reference_kl = zero
    if active.any():
        delta = logp[active] - batch['old_log_prob'][active]
        ratio = delta.exp()
        adv = batch['policy_advantage'][active]
        policy = -torch.minimum(ratio * adv, ratio.clamp(1.-clip,1.+clip) * adv).mean()
        ent = entropy[active].mean()
        approx_kl = (ratio - 1 - delta).mean()
        fraction = ((ratio - 1).abs() > clip).float().mean()
        if kl_coef > 0.:
            if ref_model is None:
                raise ValueError('positive KL coefficient requires a reference model')
            with torch.no_grad():
                ref_out = ref_model(batch)
            reference_kl = selected_policy_kl(out, ref_out, batch)[active].mean()
    v = batch['valid']
    if out['values'].shape != v.shape or not v.any():
        raise ValueError('critic needs one prediction per beat')
    value_loss = 0.5 * F.mse_loss(out['values'][v], batch['returns'][v])
    loss = policy - entropy_coef * ent
    if kl_coef > 0.:
        loss = loss + kl_coef * reference_kl
    if value_coef > 0.:
        loss = loss + value_coef * value_loss
    if not torch.isfinite(loss) or not torch.isfinite(approx_kl):
        raise FloatingPointError('non-finite recurrent PPO loss')
    optimizer.zero_grad(set_to_none=True)
    if loss.requires_grad:
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), max_grad, error_if_nonfinite=True)
        optimizer.step()
    return dict(policy_loss=float(policy.detach()), value_loss=float(value_loss.detach()),
                reference_kl=float(reference_kl.detach()), entropy=float(ent.detach()), approx_kl=float(approx_kl.detach()), clip_fraction=float(fraction.detach()),
                decisions=int(active.sum()), valid_steps=int(v.sum()))


def main(args=None):
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--race", choices=("protoss", "zerg"), default="protoss")
    p.add_argument('--group-baseline', nargs='?', const=.5, default=0., type=float, help='GAE/leave-one-out group blend in [0,1]; bare flag means 0.5')
    p.add_argument('--terminal-hp-coef', type=float, default=0.)
    p.add_argument('--checkpoint', required=True, help='frozen .pt that generated these rollout probabilities')
    p.add_argument('--ref-checkpoint', help='frozen .pt policy for the optional KL regularizer')
    p.add_argument('--kl-coef', type=float, default=0., help='coefficient of KL(current || reference) on sampled heads')
    p.add_argument('--shards', action='append', required=True, help='episode NPZ or collection directory')
    p.add_argument('--output', required=True, help='new .pt path for the next collection; .npz exported beside it')
    p.add_argument('--epochs', type=int, default=2, help='passes over one frozen rollout generation')
    p.add_argument('--batch-size', type=int, default=4, help='complete episodes per optimizer step')
    p.add_argument('--gamma', type=float, default=1.)
    p.add_argument('--lam', type=float, default=.95)
    p.add_argument('--clip', type=float, default=.2)
    p.add_argument('--entropy-coef', type=float, default=.01)
    p.add_argument('--value-coef', type=float, default=.5)
    p.add_argument('--lr', type=float, default=1e-4)
    p.add_argument('--max-grad', type=float, default=.5)
    p.add_argument('--seed', type=int, default=17)
    p.add_argument('--device', default='cpu')
    cfg = p.parse_args(args)
    if (cfg.epochs < 1 or cfg.batch_size < 1 or not 0 < cfg.clip < 1 or
            cfg.lr <= 0 or cfg.max_grad <= 0 or min(cfg.entropy_coef, cfg.value_coef) < 0):
        p.error('invalid optimization hyperparameters')
    if not np.isfinite(cfg.kl_coef) or cfg.kl_coef < 0. or (cfg.kl_coef > 0. and not cfg.ref_checkpoint):
        p.error('--kl-coef must be finite and nonnegative; a positive value requires --ref-checkpoint')
    if not 0<=cfg.group_baseline<=1 or not np.isfinite(cfg.terminal_hp_coef) or cfg.terminal_hp_coef<0:
        p.error('invalid group baseline or terminal HP coefficient')
    cfg.output = str(output_path(cfg.output))
    torch.manual_seed(cfg.seed)
    rng = np.random.default_rng(cfg.seed)
    model, saved = load_checkpoint(cfg.checkpoint, cfg.device)
    if getattr(model.config,"race","protoss") != cfg.race:
        p.error("checkpoint race mismatch")
    ref_model = None
    reference_sha = None
    if cfg.kl_coef > 0.:
        ref_model, _ = load_checkpoint(cfg.ref_checkpoint, cfg.device)
        if ref_model.config != model.config:
            p.error("reference architecture/race mismatch")
        ref_model.eval().requires_grad_(False)
        reference_sha = content_hash(cfg.ref_checkpoint)
    files = shard_files(discover_shards(cfg.shards), cfg.race)
    if not files:
        p.error('no training episodes found')
    data = [load_rollout(item, saved['numpy_sha256'], cfg.gamma, cfg.lam, cfg.terminal_hp_coef) for item in files]
    episodes, metadata = zip(*data)
    if len({m['mode'] for m in metadata}) != 1:
        raise ValueError('one training generation must use one deployment mode')
    if len({(m['initial_state_sha256'], m['sample_seed']) for m in metadata}) != len(metadata):
        raise ValueError('duplicate rollout trajectory identity')
    grouped_episodes = blend_group_baseline(episodes, metadata, cfg.group_baseline, cfg.gamma)
    decisions = normalize_policy_advantages(episodes)
    replay = replay_check(model, episodes, cfg.batch_size, cfg.device)
    opt = torch.optim.Adam(model.parameters(), lr=cfg.lr)
    # A v1 checkpoint's Adam moments have the old input shapes. Its migrated
    # weights remain valid, but the added role channels need a fresh optimizer.
    restore_optimizer = (saved['config'].get('schema_version', 1) == getattr(model.config, 'schema_version', 1)
                         and saved.get('training', {}).get('method') == 'ppo' and 'optimizer_state' in saved)
    if restore_optimizer:
        opt.load_state_dict(saved['optimizer_state'])
        for group in opt.param_groups:
            group['lr'] = cfg.lr
    history = []
    for epoch in range(1, cfg.epochs+1):
        order = rng.permutation(len(episodes))
        metrics = []
        for i in range(0, len(order), cfg.batch_size):
            batch = tensor_batch([episodes[j] for j in order[i:i+cfg.batch_size]], cfg.device)
            metrics.append(update_minibatch(model, opt, batch, cfg.clip, cfg.entropy_coef, cfg.value_coef, cfg.max_grad,
                                            ref_model=ref_model, kl_coef=cfg.kl_coef))
        row = dict(epoch=epoch, optimizer_batches=len(metrics), valid_steps=sum(x['valid_steps'] for x in metrics),
                   decisions=sum(x['decisions'] for x in metrics))
        for k in ('value_loss', 'policy_loss', 'entropy', 'approx_kl', 'reference_kl', 'clip_fraction'):
            weight = 'valid_steps' if k == 'value_loss' else 'decisions'
            row[k] = sum(x[k]*x[weight] for x in metrics) / max(1,row[weight])
        history.append(row)
        print(json.dumps(row), flush=True)
    if not all(torch.isfinite(param).all() for param in model.parameters()):
        raise FloatingPointError('non-finite updated weights')
    report = dict(method='ppo', grouped_episodes=grouped_episodes, mode=metadata[0]['mode'], dataset=describe_dataset(files),
                  parent_checkpoint_sha256=content_hash(cfg.checkpoint), policy_sha256=saved['numpy_sha256'],
                  reference_checkpoint_sha256=reference_sha, optimizer_restored=restore_optimizer,
                  options=vars(cfg), replay=replay, controlled_decisions=decisions, history=history)
    save_checkpoint(model, Path(cfg.output), report, opt)
    return report


if __name__ == '__main__':
    main()
