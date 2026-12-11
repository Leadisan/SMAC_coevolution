"""Latent-PPO / PPO+RND, with frozen-generation recurrent replay checks.

K=0 -> K>0 initialization is a separate, data-free command. Collect new on-policy
episodes from that exported snapshot before optimization. Optional bonuses are
computed once before PPO epochs and never change evaluation outcomes.
"""
import argparse
import json
from pathlib import Path
import sys

if not __package__:
    sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from rl_v4.paths import configure_runtime, output_path
configure_runtime()

import numpy as np
import torch
import torch.nn.functional as F

from rl_v3.ppo_train import (gae, load_rollout as legacy_load_rollout,
                             normalize_policy_advantages)
from rl_v3.learning_extensions import blend_group_baseline
from rl_v4.data import content_hash, discover_shards, shard_files, tensor_batch, read_training_signals
from rl_v4.model import load_checkpoint, save_checkpoint


def primitive_log_probs(out, batch):
    # Match the collector's float64 categorical probabilities; the network
    # K=0 retains the legacy arithmetic; K>0 uses portable float64 accumulation.
    mask = batch.get('effective_legal', batch['legal']).bool()
    return F.log_softmax(out['logits'].double().masked_fill(~mask, -1e9), -1)


def joint_statistics(out, batch):
    control = batch['control_mask'].bool() & batch['alive'].bool() & batch['valid'][..., None]
    logp = primitive_log_probs(out, batch)
    chosen = logp.gather(-1, batch['actions'].long()[..., None]).squeeze(-1)
    entropy = -(logp.exp() * logp).sum(-1)
    if batch.get('termination_mask', torch.zeros_like(batch['valid'])).any():
        raise ValueError('G-7 full-team collectors do not sample option termination')
    return (torch.where(control, chosen, 0.).sum(-1),
            torch.where(control, entropy, 0.).sum(-1), control.any(-1))


def selected_policy_kl(out, reference, batch):
    """Same 11 legal action heads; a K=0 reference needs no latent labels."""
    logp, logq = primitive_log_probs(out, batch), primitive_log_probs(reference, batch).detach()
    control = batch['control_mask'].bool() & batch['alive'].bool() & batch['valid'][..., None]
    divergence = (logp.exp() * (logp-logq)).sum(-1)
    return torch.where(control, divergence, 0.).sum(-1)


def load_rollout(item, expected_hash, gamma, lam, terminal_hp_coef=0., num_latents=0):
    with np.load(item.path, allow_pickle=False) as data:
        mode = json.loads(str(data['metadata_json'].item())).get('mode')
    if mode == 'option_window':
        from rl_v4.option_data import load_option_rollout
        ep, meta = load_option_rollout(item, expected_hash, gamma, lam, terminal_hp_coef)
    else:
        ep, meta = legacy_load_rollout(item, expected_hash, gamma, lam, terminal_hp_coef)
    with np.load(item.path, allow_pickle=False) as d:
        z = d['latent_z'].copy() if 'latent_z' in d else np.full(len(ep['valid']), -1, np.int64)
        # Keep observed real outcomes separate from every training-only reward.
        ep['environment_rewards'] = d['rewards'].copy()
        ep.update(read_training_signals(d, meta, len(ep['valid'])))
        if 'behavior_probabilities' in d:
            ep['behavior_probabilities'] = d['behavior_probabilities'].copy()
    if z.shape != ep['valid'].shape or not np.issubdtype(z.dtype, np.integer):
        raise ValueError('latent_z must be one integer per decision')
    if num_latents == 0:
        if np.any(z != -1) or meta.get('num_latents', 0) != 0:
            raise ValueError('K=0 requires unconditioned trajectories')
    elif (np.any((z < 0) | (z >= num_latents)) or meta.get('num_latents') != num_latents):
        raise ValueError('latent labels do not match frozen behavior policy')
    if meta['mode'] not in ('full_team', 'combat_after_muster', 'option_window'):
        raise ValueError('G-7 supports recurrent whole-team policy trajectories')
    ep['latent_z'] = z.astype(np.int64)
    if 'behavior_probabilities' in ep:
        probability = ep['behavior_probabilities']
        if (probability.shape != ep['legal'].shape or not np.isfinite(probability).all()
                or np.any(probability < 0) or np.any(probability > 1)
                or not np.allclose(probability.sum(-1), 1., rtol=0., atol=1e-10)
                or np.any(probability[~ep['effective_legal']] != 0.)):
            raise ValueError('invalid recorded behavior probabilities')
        chosen = np.take_along_axis(probability, ep['actions'][..., None], -1).squeeze(-1)
        controlled = ep['control_mask']
        if np.any(chosen[controlled] <= 0.):
            raise ValueError('executed action has zero behavior probability')
        selected = np.log(np.where(controlled, chosen, 1.)).sum(-1)
        if not np.allclose(selected, ep['old_log_prob'], rtol=0., atol=1e-6):
            raise ValueError('behavior probabilities disagree with stored joint log probability')
    return ep, meta


def verify_behavior_artifact(model, saved, source):
    """Bind training weights to the exact exported behavior artifact."""
    from rl_v4.numpy_inference import NumpyLatentPolicy
    source = Path(source)
    bundle = source if source.suffix == '.npz' else source.with_suffix('.npz')
    actual_hash = content_hash(bundle)
    if source.suffix != '.npz' and saved.get('numpy_sha256') != actual_hash:
        raise ValueError('checkpoint companion NumPy artifact hash mismatch')
    behavior = NumpyLatentPolicy.load(bundle)
    state = model.state_dict()
    if set(state) != set(behavior.w) or any(
            not np.array_equal(value.detach().cpu().numpy(), behavior.w[name]) for name, value in state.items()):
        raise ValueError('checkpoint and behavior artifact have different weights')
    if behavior.metadata['config'].get('race', 'protoss') != model.config.race or behavior.num_latents != model.config.num_latents:
        raise ValueError('behavior artifact configuration mismatch')
    saved['numpy_sha256'] = actual_hash
    return actual_hash


def resolve_replay_tolerance(model, requested=None):
    """Document legacy roundoff explicitly; never relax the latent float64 path."""
    latent = model.config.num_latents > 0
    threshold = (1e-6 if latent else 2e-5) if requested is None else requested
    if not np.isfinite(threshold) or threshold <= 0:
        raise ValueError('replay tolerance must be positive and finite')
    if latent and threshold > 1e-6:
        raise ValueError('K>0 float64 replay tolerance cannot exceed 1e-6')
    return float(threshold)


@torch.no_grad()
def replay_check(model, episodes, batch_size=4, device='cpu', tolerance=None, ratio_mode='joint'):
    if ratio_mode not in ('joint','per_agent'):
        raise ValueError('invalid PPO ratio mode')
    tolerance = resolve_replay_tolerance(model, tolerance)
    model.eval()
    errors = dict(max_joint_logp_error=0., max_value_error=0.)
    per_unit = ratio_mode == 'per_agent' or any('option_active' in ep for ep in episodes)
    if per_unit:
        errors['max_per_unit_logp_error'] = 0.
    for start in range(0, len(episodes), batch_size):
        batch = tensor_batch(episodes[start:start+batch_size], device)
        out = model(batch)
        logp, _, _ = joint_statistics(out, batch)
        valid = batch['valid']
        if per_unit:
            active = batch['control_mask'].bool() & batch['alive'].bool() & valid[...,None]
            if 'behavior_probabilities' not in batch:
                raise ValueError('per-agent replay requires recorded behavior probabilities')
            chosen = primitive_log_probs(out,batch).gather(-1,batch['actions'].long()[...,None]).squeeze(-1)
            old = batch['behavior_probabilities'].double().gather(-1,batch['actions'].long()[...,None]).squeeze(-1)
            if active.any():
                if torch.any(old[active] <= 0):
                    raise ValueError('zero behavior probability for controlled action')
                error = float((chosen[active]-old[active].log()).abs().max())
                errors['max_per_unit_logp_error'] = max(errors['max_per_unit_logp_error'],error)
        for name, actual, expected in (
                ('max_joint_logp_error', logp, batch['old_log_prob']),
                ('max_value_error', out['values'], batch['old_values'])):
            if actual.shape != valid.shape or not torch.isfinite(actual).all():
                raise ValueError('malformed replay estimate')
            error = float((actual[valid].double()-expected[valid].double()).abs().max())
            errors[name] = max(errors[name], error)
    if max(errors.values()) >= tolerance:
        raise ValueError(f'behavior replay mismatch, tolerance={tolerance}: {errors}')
    return errors


def latent_embed_norms(model):
    """Independent actor/critic codebook row norms, never a skill-quality score."""
    if not model.config.num_latents:
        return dict(actor=[], critic=[])
    with torch.no_grad():
        return {name: getattr(model, name+'_latent').weight.norm(dim=-1).cpu().tolist()
                for name in ('actor', 'critic')}


def update_minibatch(model, optimizer, batch, clip=.2, entropy_coef=.01, value_coef=.5,
                     max_grad=.5, ref_model=None, kl_coef=0., ratio_mode='joint',
                     train_public_value=True):
    if ratio_mode not in ('joint','per_agent'):
        raise ValueError('invalid PPO ratio mode')
    model.train()
    out = model(batch)
    logp, entropy, active = joint_statistics(out, batch)
    zero = out['values'].new_zeros(())
    policy = ent = approx_kl = fraction = reference_kl = zero
    control = batch['control_mask'].bool() & batch['alive'].bool() & batch['valid'][...,None]
    primitive = primitive_log_probs(out,batch)
    unit_fraction = zero
    if 'behavior_probabilities' in batch and control.any():
        old_chosen = batch['behavior_probabilities'].double().gather(-1,batch['actions'].long()[...,None]).squeeze(-1)
        selected = primitive.gather(-1,batch['actions'].long()[...,None]).squeeze(-1)
        if torch.any(old_chosen[control] <= 0):
            raise ValueError('zero probability for sampled controlled action')
        unit_delta = selected[control]-old_chosen[control].log()
        unit_fraction = ((unit_delta.exp()-1).abs()>clip).double().mean()
    elif ratio_mode == 'per_agent' and 'behavior_probabilities' not in batch:
        raise ValueError('per_agent requires behavior_probabilities')
    if active.any():
        delta = unit_delta if ratio_mode == 'per_agent' else logp[active] - batch['old_log_prob'][active]
        advantage = (batch['policy_advantage'][...,None].expand_as(control)[control]
                     if ratio_mode == 'per_agent' else batch['policy_advantage'][active])
        ratio = delta.exp()
        policy = -torch.minimum(ratio*advantage, ratio.clamp(1-clip, 1+clip)*advantage).mean()
        ent = (-(primitive.exp()*primitive).sum(-1)[control].mean()
               if ratio_mode == 'per_agent' else entropy[active].mean())
        approx_kl, fraction = (ratio-1-delta).mean(), ((ratio-1).abs()>clip).double().mean()
        if kl_coef:
            if ref_model is None:
                raise ValueError('positive KL coefficient requires reference checkpoint')
            with torch.no_grad():
                reference = ref_model(batch)
            if ratio_mode == 'per_agent':
                reference_logp = primitive_log_probs(reference,batch).detach()
                reference_kl = (primitive.exp()*(primitive-reference_logp)).sum(-1)[control].mean()
            else:
                reference_kl = selected_policy_kl(out, reference, batch)[active].mean()
    valid = batch['valid']
    value_loss = (.5*F.mse_loss(out['values'][valid], batch['returns'][valid].to(out['values'].dtype))
                  if train_public_value else zero)
    loss = policy - entropy_coef*ent + value_coef*value_loss + kl_coef*reference_kl
    if not torch.isfinite(loss):
        raise FloatingPointError('nonfinite PPO objective')
    optimizer.zero_grad(set_to_none=True)
    if loss.requires_grad:
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), max_grad, error_if_nonfinite=True)
        optimizer.step()
    return dict(policy_loss=float(policy.detach()), value_loss=float(value_loss.detach()),
                reference_kl=float(reference_kl.detach()), entropy=float(ent.detach()),
                approx_kl=float(approx_kl.detach()), clip_fraction=float(fraction.detach()),
                per_unit_clip_fraction=float(unit_fraction.detach()), ratio_mode=ratio_mode,
                decisions=int(control.sum()) if ratio_mode == 'per_agent' else int(active.sum()),
                controlled_unit_decisions=int(control.sum()), valid_steps=int(valid.sum()))


def apply_auxiliary_rewards(episodes, metadata, gamma=1., lam=.95, rnd=None, rnd_coef=0.,
                            mi=None, mi_coef=0., sandbox=None, native_reward_coef=0.,
                            native_reward_scale=20., native_reward_clip=.5,
                            native_step_only=True, native_active_only=False):
    """Freeze auxiliary targets once per rollout generation, before PPO updates."""
    metrics = dict(rnd_loss=0., intrinsic_mean=0., mi_loss=0., mi_bonus_mean=0.,
                   reward_hook_abs_sum=0., reward_hook_abs_sum_by_z={},
                   native_reward_mean_per_ep=0., native_reward_abs_sum=0.,
                   native_reward_abs_mean_per_ep=0., native_reward_coef=float(native_reward_coef),
                   unshaped_win_rate=float(np.mean([m['outcome']=='win' for m in metadata])))
    rnd_x, rnd_rewards = None, [None]*len(episodes)
    if rnd_coef:
        from rl_v4.rnd import public_relative_features
        vectors = [public_relative_features(ep) for ep in episodes]
        selectors = [ep['control_mask'].any(-1) & ep['valid'] for ep in episodes]
        rnd_x = np.concatenate([x[active] for x, active in zip(vectors, selectors)])
        if not len(rnd_x):
            raise ValueError('RND requires at least one controlled decision')
        # RND novelty is measured before fitting the predictor to this generation.
        raw = rnd.intrinsic(rnd_x, update_stats=True)
        offset = 0
        for i, (x, active) in enumerate(zip(vectors, selectors)):
            count = int(active.sum())
            rnd_rewards[i] = np.zeros(len(x), np.float32)
            rnd_rewards[i][active] = raw[offset:offset+count]
            offset += count
        metrics['intrinsic_mean'] = float(np.mean(raw))
    mi_rewards = [None]*len(episodes)
    if mi_coef:
        with torch.no_grad():
            _, mi_rewards, info = mi.loss_and_bonus(episodes)
        metrics.update({k: float(v) for k, v in info.items()})
    for i, ep in enumerate(episodes):
        reward = ep['rewards'].copy()
        control = ep['control_mask'].any(-1) & ep['valid']
        if rnd_coef:
            ep['rnd_reward'] = np.where(control, rnd_rewards[i], 0.).astype(np.float32)
            reward += rnd_coef*ep['rnd_reward']
        if mi_coef:
            ep['mi_reward'] = np.where(control, np.asarray(mi_rewards[i]), 0.).astype(np.float32)
            reward += mi_coef*ep['mi_reward']
        if sandbox is not None:
            from rl_v4.reward_sandbox import public_reward_steps, public_unit_relational_steps
            project = public_unit_relational_steps if sandbox.schema == 'unit_relational_v1' else public_reward_steps
            bonus = sandbox.episode_rewards(project(ep), active=control)
            ep['hook_reward'] = np.where(control, bonus, 0.).astype(np.float64)
            reward = reward.astype(np.float64)
            reward += ep['hook_reward']
            metrics['reward_hook_abs_sum'] += float(np.abs(ep['hook_reward']).sum())
            for z in np.unique(ep['latent_z'][control]):
                key = str(int(z))
                amount = float(np.abs(ep['hook_reward'][control & (ep['latent_z'] == z)]).sum())
                metrics['reward_hook_abs_sum_by_z'][key] = metrics['reward_hook_abs_sum_by_z'].get(key, 0.) + amount
        if native_reward_coef:
            from rl_v4.native_reward import native_bonus
            bonus = native_bonus(ep, native_reward_coef, native_reward_scale, native_reward_clip,
                                 native_step_only, native_active_only)
            ep['native_training_reward'] = bonus
            reward = reward.astype(np.float64) + bonus
            metrics['native_reward_mean_per_ep'] += float(bonus.sum()) / len(episodes)
            metrics['native_reward_abs_sum'] += float(np.abs(bonus).sum())
        if not np.isfinite(reward).all():
            raise FloatingPointError('nonfinite shaped reward')
        ep['training_rewards'] = reward
        bootstrap = float(metadata[i].get('bootstrap_value', 0.))
        ep['advantage'], ep['returns'] = gae(reward, ep['old_values'], ep['terminated'],
                                           ep['truncated'], bootstrap, gamma, lam)
    metrics['native_reward_abs_mean_per_ep'] = metrics['native_reward_abs_sum'] / max(1, len(episodes))
    return metrics, rnd_x


def parser():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--race', choices=('protoss', 'zerg'), default='protoss')
    sources = p.add_mutually_exclusive_group(required=True)
    sources.add_argument('--checkpoint')
    sources.add_argument('--init-checkpoint')
    p.add_argument('--num-latents', type=int, default=None)
    p.add_argument('--latent-init-scale', type=float, default=.05)
    p.add_argument('--ref-checkpoint')
    p.add_argument('--kl-coef', type=float, default=0.)
    p.add_argument('--group-baseline', nargs='?', const=.5, default=0., type=float)
    p.add_argument('--terminal-hp-coef', type=float, default=0.)
    p.add_argument('--rnd-coef', type=float, default=0.)
    p.add_argument('--rnd-clip', type=float, default=1.)
    p.add_argument('--rnd-lr', type=float, default=None, help='RND predictor LR; default follows --lr')
    p.add_argument('--rnd-decay', type=float, default=.8)
    p.add_argument('--rnd-normalizer-mode', choices=('rms', 'centered'), default='rms')
    p.add_argument('--mi-coef', type=float, default=0.)
    p.add_argument('--mi-lr', type=float, default=1e-3)
    p.add_argument('--mi-steps', type=int, default=8, help='discriminator optimizer updates per PPO epoch')
    p.add_argument('--replay-tol', type=float, default=None,
                   help='automatic: 2e-5 for K=0, 1e-6 for K>0; latent maximum is 1e-6')
    p.add_argument('--reward-hook', default=None)
    p.add_argument('--reward-schema', choices=('relative_v1','unit_relational_v1'), default='relative_v1')
    p.add_argument('--ratio-mode', choices=('joint','per_agent'), default='joint')
    p.add_argument('--critic-mode', choices=('obs', 'ctde_state'), default='obs')
    p.add_argument('--ctde-lr', type=float, default=3e-4)
    p.add_argument('--ctde-hidden', type=int, default=128)
    p.add_argument('--ctde-warmup-epochs', type=int, default=3)
    p.add_argument('--value-clip', type=float, default=None, help='Optional CTDE value clipping against frozen generation values')
    p.add_argument('--native-reward-coef', type=float, default=0.)
    p.add_argument('--native-reward-scale', type=float, default=20.)
    p.add_argument('--native-reward-clip', type=float, default=.5)
    p.add_argument('--native-step-only', action=argparse.BooleanOptionalAction, default=True,
                   help='Drop the whole final native reward, including win bonus (default)')
    p.add_argument('--native-active-only', action=argparse.BooleanOptionalAction, default=False)
    p.add_argument('--native-reward-end-coef', type=float, default=None)
    p.add_argument('--native-anneal-generations', type=int, default=0)
    p.add_argument('--generation', type=int, default=0, help='Zero-based generation for explicit reproducible native-reward annealing')
    p.add_argument('--reward-cap', type=float, default=.25)
    p.add_argument('--lr', type=float, default=1e-4)
    p.add_argument('--epochs', type=int, default=2)
    p.add_argument('--batch-size', type=int, default=4)
    p.add_argument('--entropy-coef', type=float, default=.01)
    p.add_argument('--value-coef', type=float, default=.5)
    p.add_argument('--gamma', type=float, default=1.)
    p.add_argument('--lam', type=float, default=.95)
    p.add_argument('--clip', type=float, default=.2)
    p.add_argument('--max-grad', type=float, default=.5)
    p.add_argument('--seed', type=int, default=17)
    p.add_argument('--device', default='cpu')
    p.add_argument('--shards', action='append', default=[])
    p.add_argument('--output', required=True)
    p.add_argument('--dry-run', action='store_true', help='validate inputs without optimizer or environment work')
    return p


def main(args=None):
    p = parser()
    cfg = p.parse_args(args)
    from rl_v4.native_reward import annealed_coefficient
    try:
        native_coef = annealed_coefficient(cfg.native_reward_coef, cfg.native_reward_end_coef,
                                           cfg.generation, cfg.native_anneal_generations)
    except ValueError as exc:
        p.error(str(exc))
    if (not np.isfinite(cfg.ctde_lr) or cfg.ctde_lr <= 0 or cfg.ctde_hidden < 1
            or cfg.ctde_warmup_epochs < 0 or not np.isfinite(cfg.native_reward_scale) or cfg.native_reward_scale <= 0
            or not np.isfinite(cfg.native_reward_clip) or cfg.native_reward_clip <= 0
            or (cfg.value_clip is not None and (not np.isfinite(cfg.value_clip) or cfg.value_clip <= 0))):
        p.error('invalid CTDE or native reward parameters')
    rnd_lr = cfg.lr if cfg.rnd_lr is None else cfg.rnd_lr
    if (not np.isfinite(rnd_lr) or rnd_lr <= 0 or not np.isfinite(cfg.mi_lr) or cfg.mi_lr <= 0
            or not 0 <= cfg.rnd_decay < 1 or cfg.mi_steps < 1
            or (cfg.replay_tol is not None and (not np.isfinite(cfg.replay_tol) or cfg.replay_tol <= 0))):
        p.error('invalid RND/MI learning parameters or replay tolerance')
    for key in ('kl_coef', 'terminal_hp_coef', 'rnd_coef', 'mi_coef', 'entropy_coef',
                'value_coef', 'latent_init_scale', 'reward_cap'):
        value = getattr(cfg, key)
        if not np.isfinite(value) or value < 0:
            p.error(key+' must be finite and nonnegative')
    if (cfg.epochs < 1 or cfg.batch_size < 1 or not np.isfinite(cfg.lr) or cfg.lr <= 0
            or not 0 < cfg.clip < 1 or not np.isfinite(cfg.max_grad) or cfg.max_grad <= 0
            or not 0 <= cfg.gamma <= 1 or not 0 <= cfg.lam <= 1
            or not 0 <= cfg.group_baseline <= 1 or not 0 < cfg.rnd_clip < float('inf')
            or (cfg.num_latents is not None and cfg.num_latents < 0)):
        p.error('invalid optimization parameters')
    if cfg.kl_coef and not cfg.ref_checkpoint:
        p.error('--kl-coef requires --ref-checkpoint')
    if cfg.init_checkpoint and cfg.shards:
        p.error('hotstart must export a frozen snapshot before collecting on-policy shards')
    if cfg.checkpoint and not cfg.shards:
        p.error('--checkpoint requires --shards; use --init-checkpoint to export initialization')
    destination = output_path(cfg.output)
    if destination.suffix != '.pt':
        p.error('--output must be a new .pt path')
    if not cfg.dry_run and (destination.exists() or destination.with_suffix('.npz').exists()):
        raise FileExistsError('checkpoint outputs are immutable')
    sandbox = None
    if cfg.reward_hook:
        from rl_v4.reward_sandbox import RewardSandbox
        sandbox = RewardSandbox.from_spec(cfg.reward_hook, cap=cfg.reward_cap, schema=cfg.reward_schema)
    torch.manual_seed(cfg.seed)
    rng = np.random.default_rng(cfg.seed)
    runtime_device = 'cpu' if cfg.dry_run else cfg.device
    model, saved = load_checkpoint(cfg.checkpoint or cfg.init_checkpoint, runtime_device,
                                   num_latents=cfg.num_latents if cfg.init_checkpoint else None,
                                   latent_init_scale=cfg.latent_init_scale, seed=cfg.seed)
    if model.config.race != cfg.race:
        raise ValueError('checkpoint race mismatch')
    K = model.config.num_latents
    replay_tolerance = resolve_replay_tolerance(model, cfg.replay_tol)
    if cfg.checkpoint and cfg.num_latents is not None and cfg.num_latents != K:
        raise ValueError('--checkpoint cannot change the frozen latent cardinality')
    if cfg.mi_coef and K < 2:
        raise ValueError('trajectory discrimination requires at least two latents')
    if cfg.init_checkpoint:
        report = dict(method='Latent-PPO' if K else 'PPO', stage='initialization_only',
                      options=vars(cfg), parent_sha256=content_hash(cfg.init_checkpoint),
                      sc2_games=0, optimizer_steps=0)
        if not cfg.dry_run:
            save_checkpoint(model, destination, report)
        print(json.dumps(report), flush=True)
        return report
    verify_behavior_artifact(model, saved, cfg.checkpoint)
    reference, ref_sha = None, None
    if cfg.kl_coef:
        reference, _ = load_checkpoint(cfg.ref_checkpoint, runtime_device)
        if reference.config.race != cfg.race or reference.config.num_latents not in (0, K):
            raise ValueError('reference must share race/action semantics and have K=0 or matching K')
        reference.eval().requires_grad_(False)
        ref_sha = content_hash(cfg.ref_checkpoint)
    files = shard_files(discover_shards(cfg.shards), cfg.race)
    if not files:
        raise ValueError('no complete training shards')
    data = [load_rollout(item, saved['numpy_sha256'], cfg.gamma, cfg.lam,
                         cfg.terminal_hp_coef, K) for item in files]
    episodes, metadata = map(list, zip(*data))
    for item, meta in zip(files, metadata):
        with np.load(item.path, allow_pickle=False) as d:
            meta['bootstrap_value'] = float(d['bootstrap_value'].item())
    if len({m['mode'] for m in metadata}) != 1:
        raise ValueError('one generation must use one deployment mode')
    identities = [(m['initial_state_sha256'], m['sample_seed']) for m in metadata]
    if len(set(identities)) != len(identities):
        raise ValueError('duplicate trajectory identity')
    if metadata[0]['mode'] == 'option_window':
        for key in ('schedule_sha256','expert_sha256','library_sha256','source_sha256'):
            if len({m.get(key) for m in metadata}) != 1 or metadata[0].get(key) is None:
                raise ValueError('one option generation must use one frozen '+key)
    replay = replay_check(model, episodes, cfg.batch_size, runtime_device, replay_tolerance, cfg.ratio_mode)
    replay.update(tolerance=replay_tolerance,
                  arithmetic='float64_latent' if K else 'legacy_float32')
    if native_coef:
        from rl_v4.native_reward import native_bonus
        for episode in episodes:
            native_bonus(episode, native_coef, cfg.native_reward_scale, cfg.native_reward_clip,
                         cfg.native_step_only, cfg.native_active_only)
    ctde = ctde_optimizer = None
    ctde_report = None
    if cfg.critic_mode == 'ctde_state':
        from rl_v4 import ctde as ctde_tools
        ctde_tools.validate_episodes(episodes, num_latents=K)
        if any(ep['truncated'].any() or not ep['terminated'][-1] for ep in episodes):
            raise ValueError('CTDE requires complete terminal episodes; privileged cutoff bootstrap is not recorded')
    if cfg.dry_run:
        report = dict(dry_run=True, episodes=len(episodes), replay=replay, sc2_games=0,
                      optimizer_steps=0, options=vars(cfg))
        print(json.dumps(report), flush=True)
        return report
    optimizer = torch.optim.Adam(model.parameters(), lr=cfg.lr)
    if saved.get('training', {}).get('method') in ('Latent-PPO', 'PPO+RND', 'PPO') and 'optimizer_state' in saved:
        optimizer.load_state_dict(saved['optimizer_state'])
        for group in optimizer.param_groups:
            group['lr'] = cfg.lr
    auxiliary_state = saved.get('auxiliary_state', {})
    rnd = rnd_opt = mi = mi_opt = None
    has_control = any(ep['control_mask'].any() for ep in episodes)
    auxiliary_skipped = []
    if cfg.rnd_coef or cfg.mi_coef:
        from rl_v4.rnd import public_relative_features
        feature_dim = public_relative_features(episodes[0]).shape[-1]
    if cfg.rnd_coef and has_control:
        from rl_v4.rnd import RND
        rnd = RND(feature_dim, seed=cfg.seed, clip=cfg.rnd_clip, decay=cfg.rnd_decay,
                  normalizer_mode=cfg.rnd_normalizer_mode).to(cfg.device)
        rnd_opt = torch.optim.Adam(rnd.predictor.parameters(), lr=rnd_lr)
        if 'rnd' in auxiliary_state:
            rnd.load_state_dict(auxiliary_state['rnd'])
            rnd_opt.load_state_dict(auxiliary_state['rnd_optimizer'])
            for group in rnd_opt.param_groups:
                group['lr'] = rnd_lr
    if cfg.mi_coef:
        from rl_v4.mi import TrajectoryDiscriminator
        observed = np.unique(np.concatenate([ep['latent_z'][ep['control_mask'].any(-1)] for ep in episodes]))
        if len(observed) < 2 and metadata[0]['mode'] != 'option_window':
            raise ValueError('trajectory discrimination needs at least two observed controlled latent labels')
        if len(observed) >= 2:
            mi = TrajectoryDiscriminator(feature_dim, K, seed=cfg.seed).to(cfg.device)
            mi_opt = torch.optim.Adam(mi.parameters(), lr=cfg.mi_lr)
            if 'mi' in auxiliary_state:
                mi.load_state_dict(auxiliary_state['mi'])
                mi_opt.load_state_dict(auxiliary_state['mi_optimizer'])
                for group in mi_opt.param_groups:
                    group['lr'] = cfg.mi_lr
        else:
            auxiliary_skipped.append('MI: fewer than two controlled latent labels')
    if cfg.rnd_coef and not has_control:
        auxiliary_skipped.append('RND: no controlled decisions')
    bonus_metrics, rnd_x = apply_auxiliary_rewards(episodes, metadata, cfg.gamma, cfg.lam,
            rnd, cfg.rnd_coef if rnd is not None else 0., mi, cfg.mi_coef if mi is not None else 0., sandbox,
            native_coef, cfg.native_reward_scale, cfg.native_reward_clip, cfg.native_step_only,
            cfg.native_active_only)
    if cfg.critic_mode == 'ctde_state':
        ctde, ctde_optimizer, resumed = ctde_tools.prepare_critic(saved, episodes, num_latents=K,
            hidden_dim=cfg.ctde_hidden, lr=cfg.ctde_lr, device=cfg.device, seed=cfg.seed)
        for episode in episodes:
            # Monte-Carlo target for first-generation calibration, independent
            # of either critic's initial/random values. No terminal bootstrap.
            target = np.zeros(len(episode['valid']), np.float32)
            tail = 0.
            for t in reversed(range(len(target))):
                tail = float(episode['training_rewards'][t]) + cfg.gamma * tail
                target[t] = tail
            episode['ctde_warmup_returns'] = target
        warmup_report = ctde_tools.warmup(ctde, ctde_optimizer, episodes,
            epochs=0 if resumed else cfg.ctde_warmup_epochs, batch_size=cfg.batch_size,
            target_key='ctde_warmup_returns', seed=cfg.seed, max_grad=cfg.max_grad)
        frozen_values = ctde_tools.predict_values(ctde, episodes, batch_size=cfg.batch_size)
        for episode, values in zip(episodes, frozen_values):
            episode['ctde_old_values'] = values.copy()
            episode['advantage'], episode['returns'] = gae(episode['training_rewards'], values,
                episode['terminated'], episode['truncated'], 0., cfg.gamma, cfg.lam)
        ctde_report = dict(resumed=resumed, warmup=warmup_report,
                           first_generation_warmup_only=True, state_dim=episodes[0]['ctde_state'].shape[-1])
    initial_embed_norms = latent_embed_norms(model)
    grouped = blend_group_baseline(episodes, metadata, cfg.group_baseline, cfg.gamma)
    decisions = normalize_policy_advantages(episodes)
    history = []
    for epoch in range(1, cfg.epochs+1):
        order, metrics = rng.permutation(len(episodes)), []
        ctde_metrics = []
        for start in range(0, len(order), cfg.batch_size):
            selected_episodes = [episodes[i] for i in order[start:start+cfg.batch_size]]
            batch = tensor_batch(selected_episodes, cfg.device)
            metrics.append(update_minibatch(model, optimizer, batch, cfg.clip, cfg.entropy_coef,
                           cfg.value_coef, cfg.max_grad, reference, cfg.kl_coef, cfg.ratio_mode,
                           train_public_value=ctde is None))
            if ctde is not None:
                privileged_batch = ctde_tools.ctde_batch(selected_episodes, cfg.device,
                    target_key='returns', old_value_key='ctde_old_values')
                ctde_metrics.append(ctde_tools.update(ctde, ctde_optimizer, privileged_batch,
                                                      value_clip=cfg.value_clip, max_grad=cfg.max_grad))
        row = dict(epoch=epoch, **bonus_metrics)
        for key in ('policy_loss', 'value_loss', 'reference_kl', 'entropy', 'approx_kl', 'clip_fraction'):
            weight = 'valid_steps' if key == 'value_loss' else 'decisions'
            row[key] = sum(x[key]*x[weight] for x in metrics)/max(1, sum(x[weight] for x in metrics))
        if rnd is not None:
            # Bound auxiliary minibatches by decisions rather than loading a
            # potentially large generation onto the accelerator at once.
            losses = []
            for start in range(0, len(rnd_x), 1024):
                rnd_opt.zero_grad(set_to_none=True)
                loss = rnd.loss(rnd_x[start:start+1024])
                loss.backward()
                rnd_opt.step()
                losses.append(float(loss.detach()))
            row['rnd_loss'] = float(np.mean(losses))
        if mi is not None:
            from rl_v4.mi import train_discriminator
            row.update(train_discriminator(mi, mi_opt, episodes, steps=cfg.mi_steps,
                                           batch_size=128, rng=rng))
            row['mi_loss'] = row['mi_loss_after']
            row['mi_accuracy'] = row['mi_accuracy_after']
            # mi_bonus_mean remains the frozen value used by this PPO generation.
            row['mi_bonus_mean'] = bonus_metrics['mi_bonus_mean']
            row['mi_bonus_mean_frozen'] = bonus_metrics['mi_bonus_mean']
        row['latent_embed_norms'] = latent_embed_norms(model)
        if ctde is not None:
            measured = ctde_tools.value_metrics(ctde, episodes, target_key='returns', batch_size=cfg.batch_size)
            row['ctde_value_metrics'] = measured
            row['ctde_explained_variance'] = measured['ctde_explained_variance']
            row['ctde_update_metrics'] = ctde_metrics
            row['critic_mode'] = 'ctde_state'
        units = sum(x['controlled_unit_decisions'] for x in metrics)
        row.update(ratio_mode=cfg.ratio_mode, controlled_unit_decisions=units,
                   per_unit_clip_fraction=sum(x['per_unit_clip_fraction']*x['controlled_unit_decisions'] for x in metrics)/max(1,units))
        history.append(row)
        print(json.dumps(row), flush=True)
    auxiliary = {}
    # A generation without qualifying windows is not a request to forget the
    # curiosity/discriminator history. Restore these untouched on the next one.
    for name, enabled, instance in (('rnd',cfg.rnd_coef,rnd),('mi',cfg.mi_coef,mi)):
        if enabled and instance is None:
            for key in (name,name+'_optimizer',name+'_config'):
                if key in auxiliary_state:
                    auxiliary[key] = auxiliary_state[key]
    if rnd is not None:
        auxiliary.update(rnd=rnd.state_dict(), rnd_optimizer=rnd_opt.state_dict(),
                         rnd_config=rnd.configuration())
    if mi is not None:
        auxiliary.update(mi=mi.state_dict(), mi_optimizer=mi_opt.state_dict(),
                         mi_config=dict(lr=cfg.mi_lr, steps_per_epoch=cfg.mi_steps, batch_size=128))
    report = dict(method='Latent-PPO' if K else ('PPO+RND' if cfg.rnd_coef else 'PPO'),
                  options=vars(cfg), mode=metadata[0]['mode'], episodes=len(episodes),
                  replay=replay, history=history, controlled_decisions=decisions,
                  grouped_episodes=grouped, parent_sha256=content_hash(cfg.checkpoint),
                  reference_sha256=ref_sha, unshaped_win_rate=bonus_metrics['unshaped_win_rate'],
                  latent_embed_norms=latent_embed_norms(model), initial_latent_embed_norms=initial_embed_norms,
                  reward_hook_abs_sum_by_z=bonus_metrics['reward_hook_abs_sum_by_z'])
    report.update(ratio_mode=cfg.ratio_mode, auxiliary_skipped=auxiliary_skipped,
                  active_episodes=sum(bool(ep['control_mask'].any()) for ep in episodes),
                  active_windows=sum(len(m.get('window_events',[])) for m in metadata),
                  controlled_unit_decisions=sum(int(ep['control_mask'].sum()) for ep in episodes))
    if rnd is not None:
        report['rnd'] = dict(rnd.configuration(), lr=rnd_lr,
                             previous_config=auxiliary_state.get('rnd_config'),
                             restored='rnd' in auxiliary_state,
                             migrated_legacy_second_moment=('rnd' in auxiliary_state and
                                 'normalizer.second_moment' not in auxiliary_state['rnd']))
    if mi is not None:
        report['mi'] = dict(lr=cfg.mi_lr, steps_per_epoch=cfg.mi_steps, batch_size=128,
                            total_updates=sum(row.get('mi_updates', 0) for row in history),
                            bonus_protocol='frozen_before_all_ppo_epochs')
    if sandbox is not None:
        report['reward_hook'] = dict(source_path=sandbox.source_path, sha256=sandbox.source_sha256,
                                     cap=sandbox.cap, cap_kind='sum_absolute_per_episode',schema=sandbox.schema)
    report.update(critic_mode=cfg.critic_mode,
        native_reward_mean_per_ep=bonus_metrics['native_reward_mean_per_ep'],
        native_reward_abs_sum=bonus_metrics['native_reward_abs_sum'],
        native_reward_abs_mean_per_ep=bonus_metrics['native_reward_abs_mean_per_ep'],
        native_reward_effective_coef=native_coef)
    ctde_extra = {}
    if ctde is not None:
        ctde_report['final'] = ctde_tools.value_metrics(ctde, episodes, target_key='returns', batch_size=cfg.batch_size)
        report['ctde'] = ctde_report
        report['ctde_explained_variance'] = ctde_report['final']['ctde_explained_variance']
        ctde_extra = ctde_tools.checkpoint_extra(ctde, ctde_optimizer)
    elif 'ctde_critic_state' in saved:
        # Temporarily selecting obs is not a request to erase a trained critic.
        ctde_extra = {key: saved[key] for key in ('ctde_critic_state', 'ctde_critic_optimizer', 'ctde_critic_config')}
    save_checkpoint(model, destination, report, optimizer, auxiliary_state=auxiliary, **ctde_extra)
    if ctde is not None:
        # Prove deployment weights contain exactly the public model parameters.
        exported_saved = torch.load(destination, map_location='cpu', weights_only=True)
        verify_behavior_artifact(model, exported_saved, destination)
    destination.with_suffix('.training.json').write_text(json.dumps(report, indent=2, ensure_ascii=False)+'\n')
    return report


if __name__ == '__main__':
    main()
