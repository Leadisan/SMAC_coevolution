"""Validation for complete on-policy option windows, without old-mode coercion."""
import json
import numpy as np
from .data import PPO_KEYS, read_inputs, read_training_signals, validate_actions


def load_option_rollout(item, expected_hash, gamma, lam, terminal_hp_coef=0.):
    # Learner-only imports stay local; collection imports no Torch.
    from rl_v3.ppo_train import gae
    from rl_v3.learning_extensions import add_terminal_hp
    with np.load(item.path, allow_pickle=False) as data:
        meta = json.loads(str(data['metadata_json'].item()))
        if (str(data['model_sha256'].item()) != expected_hash or meta.get('model_sha256') != expected_hash
                or meta.get('mode') != 'option_window' or meta.get('race') != 'zerg'
                or meta.get('purpose') != 'training' or meta.get('collection_mode') != 'option_train'
                or meta.get('library') != 'K1' or meta.get('sampling') != 'categorical_temperature_1'):
            raise ValueError('on-policy option requires K1 stochastic training and matching checkpoint')
        ep = read_inputs(data,'zerg')
        ep.update(read_training_signals(data, meta, len(ep['valid'])))
        ep.update({k: data[k].copy() for k in PPO_KEYS})
        for k in ('effective_legal','behavior_probabilities','option_active','option_window_id','option_step','window_mask'):
            if k not in data:
                raise ValueError('missing option rollout field: '+k)
            ep[k] = data[k].copy()
        base = data['base_action'].copy()
        bootstrap = float(data['bootstrap_value'].item())
    validate_actions(ep,'actions')
    n = len(ep['valid'])
    for k in ('old_log_prob','old_values','rewards','terminated','truncated','termination_action','termination_mask',
              'option_active','option_window_id','option_step'):
        if ep[k].shape != (n,):
            raise ValueError('one option scalar per step required: '+k)
    for k in ('valid','alive','legal','control_mask','terminated','truncated','termination_mask','option_active','window_mask','effective_legal'):
        if ep[k].dtype != bool:
            raise ValueError('boolean option mask required: '+k)
    for k in ('old_log_prob','old_values','rewards'):
        if not np.isfinite(ep[k]).all():
            raise ValueError('nonfinite option estimates')
    control, active, effective = ep['control_mask'], ep['option_active'], ep['effective_legal']
    if (control.shape != (n,5) or ep['window_mask'].shape != (n,5) or np.any(control & ~ep['alive'])
            or not np.array_equal(control,ep['window_mask']) or np.any(control & ~active[:,None])):
        raise ValueError('controlled option scope must match live window_mask')
    if (effective.shape != ep['legal'].shape or np.any(effective & ~ep['legal'])
            or np.any(control & ~effective.any(-1))
            or np.any(control & ~np.take_along_axis(effective,ep['actions'][...,None],-1).squeeze(-1))):
        raise ValueError('invalid option effective action mask')
    if base.shape != (n,5) or not np.array_equal(base[~control],ep['actions'][~control]):
        raise ValueError('outside option scope must execute scheduled expert commands')
    if ep['termination_mask'].any() or np.any(ep['termination_action'] != 0):
        raise ValueError('G-9 training uses exogenous scheduler exits, not learned stopping probabilities')
    wid, step = ep['option_window_id'],ep['option_step']
    if (wid.dtype.kind not in 'iu' or step.dtype.kind not in 'iu'
            or np.any(wid[~active] != -1) or np.any(step[~active] != -1)
            or np.any(wid[active] < 0) or np.any(step[active] < 0)):
        raise ValueError('invalid option window identifiers')
    ids = list(dict.fromkeys(wid[active].tolist()))
    if ids and ids != list(range(len(ids))):
        raise ValueError('option windows must be sequentially numbered')
    events = meta.get('window_events',[])
    if len(events) != len(ids):
        raise ValueError('option event count does not match windows')
    for window_id in ids:
        positions = np.flatnonzero(active & (wid==window_id))
        if not np.array_equal(positions,np.arange(positions[0],positions[-1]+1)) or not np.array_equal(step[positions],np.arange(len(positions))):
            raise ValueError('noncontiguous option window')
        event = events[window_id]
        if event.get('entry_step') != int(positions[0]) or event.get('end_step') != int(positions[-1]+1):
            raise ValueError('window events must use exclusive end_step')
    if (not ep['terminated'][-1] or ep['terminated'][:-1].any() or ep['truncated'].any() or bootstrap != 0.
            or ep['rewards'][:-1].any() or ep['rewards'][-1] != float(meta['outcome']=='win')):
        raise ValueError('option shards must be complete terminal win-only episodes')
    ep['rewards'] = add_terminal_hp(ep['rewards'],ep['terminated'],meta,terminal_hp_coef)
    ep['advantage'],ep['returns'] = gae(ep['rewards'],ep['old_values'],ep['terminated'],ep['truncated'],bootstrap,gamma,lam)
    return ep,meta
