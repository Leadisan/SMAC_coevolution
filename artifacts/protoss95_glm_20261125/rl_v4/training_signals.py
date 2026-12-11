"""Torch-free capture of training-only native state and raw native reward.

No state from this module is passed to a public feature builder or NumPy policy.
Evaluation is an explicit no-op: it does not even resolve ``get_state``.
"""
import numpy as np


class TrainingSignals:
    def __init__(self, purpose='training', require_ctde_state=False, state_getter=None):
        if purpose not in ('training', 'evaluation'):
            raise ValueError('invalid signal purpose')
        if purpose == 'evaluation' and require_ctde_state:
            raise ValueError('evaluation cannot require privileged state')
        self.enabled = purpose == 'training'
        self.required = bool(require_ctde_state)
        self.state_getter = state_getter
        self.dimension = None
        self.has_state = None
        self.pending = False
        self.current = None

    def before_step(self, env):
        if not self.enabled:
            return
        if self.pending:
            raise ValueError('each pre-decision state needs exactly one native reward')
        getter = self.state_getter
        if getter is None:
            native = getattr(env, 'env', env)
            getter = getattr(native, 'get_state', None)
        if getter is None:
            if self.required:
                raise ValueError('CTDE collection requires env.env.get_state()')
            value = None
        else:
            raw = np.asarray(getter())
            if raw.ndim != 1 or not raw.size or not np.isfinite(raw).all():
                raise ValueError('native CTDE state must be a nonempty finite vector')
            value = raw.astype(np.float32, copy=True)
            if not np.isfinite(value).all():
                raise ValueError('native CTDE state is outside float32 range')
            if self.dimension is not None and value.size != self.dimension:
                raise ValueError('native CTDE state dimension changed inside an episode')
            self.dimension = value.size
        available = value is not None
        if self.has_state is not None and available != self.has_state:
            raise ValueError('partial CTDE state capture is not a complete trajectory')
        self.has_state = available
        self.current, self.pending = value, True

    def after_step(self, record, native_reward):
        if not self.enabled:
            return
        if not self.pending:
            raise ValueError('capture state before the corresponding native decision')
        reward = np.asarray(native_reward)
        if reward.ndim != 0 or not np.isfinite(reward).all():
            raise ValueError('native reward must be a finite scalar')
        reward = np.float32(reward)
        if not np.isfinite(reward):
            raise ValueError('native reward is outside float32 range')
        # Never touch rewards/environment_rewards/outcome. These raw native
        # values are merely training inputs, not the environment win metric.
        record['native_rewards'] = reward
        if self.current is not None:
            record['ctde_state'] = self.current.copy()
        self.pending, self.current = False, None


def signal_metadata(records, purpose):
    counts = {key: sum(key in row for row in records) for key in ('ctde_state', 'native_rewards')}
    if purpose != 'training':
        if any(counts.values()):
            raise ValueError('evaluation trajectories cannot contain training-only signals')
        return dict(has_ctde_state=False, ctde_state_dim=0, has_native_rewards=False, native_reward_sum=0.)
    for key, count in counts.items():
        if count not in (0, len(records)):
            raise ValueError('incomplete training signal: ' + key)
    states = np.asarray([r['ctde_state'] for r in records]) if counts['ctde_state'] else None
    rewards = np.asarray([r['native_rewards'] for r in records]) if counts['native_rewards'] else None
    if states is not None and (states.ndim != 2 or states.shape[1] == 0 or states.dtype != np.float32
                               or not np.isfinite(states).all()):
        raise ValueError('invalid CTDE trajectory tensor')
    if rewards is not None and (rewards.shape != (len(records),) or rewards.dtype != np.float32
                                or not np.isfinite(rewards).all()):
        raise ValueError('invalid native reward trajectory tensor')
    return dict(has_ctde_state=states is not None, ctde_state_dim=0 if states is None else states.shape[1],
                has_native_rewards=rewards is not None,
                native_reward_sum=0. if rewards is None else float(rewards.astype(np.float64).sum()))
