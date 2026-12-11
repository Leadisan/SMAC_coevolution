"""Training-only native reward weighting, separate from win-only evaluation.

SMAC scales rewards by max_reward/reward_scale_rate, NOT by reward_scale_rate
alone. Dividing the returned reward by 20 is another chosen normalization; the
scaled win bonus is 200*20/max_reward. Drop the complete terminal beat by
default so no guessed constant or data-dependent spike detector is needed.
"""
import math
import numpy as np


def annealed_coefficient(start, end=None, generation=0, generations=0):
    if (not math.isfinite(start) or start < 0
            or (end is not None and (not math.isfinite(end) or end < 0))
            or type(generation) is not int or generation < 0
            or type(generations) is not int or generations < 0):
        raise ValueError('invalid native reward annealing schedule')
    if end is None:
        if generations:
            raise ValueError('native annealing requires an explicit end coefficient')
        return float(start)
    if generations <= 0:
        raise ValueError('native annealing needs positive anneal-generations')
    fraction = min(1., generation / generations)
    return float(start + (end - start) * fraction)


def native_bonus(episode, coefficient=0., scale=20., clip=.5, step_only=True, active_only=False):
    if (not math.isfinite(coefficient) or coefficient < 0 or not math.isfinite(scale) or scale <= 0
            or not math.isfinite(clip) or clip <= 0):
        raise ValueError('invalid native reward coefficient/normalization/clip')
    n = len(episode['valid'])
    bonus = np.zeros(n, np.float64)
    if coefficient == 0:
        return bonus
    if 'native_rewards' not in episode:
        raise ValueError('positive native reward coefficient requires native_rewards')
    raw = np.asarray(episode['native_rewards'])
    if raw.shape != (n,) or not np.isfinite(raw).all():
        raise ValueError('native_rewards must be finite [T]')
    selected = np.asarray(episode['valid'], bool).copy()
    if active_only:
        selected &= np.asarray(episode['control_mask'], bool).any(-1)
    if step_only:
        # Last observed transition is dropped even on timeouts/cutoffs. This
        # intentionally discards its damage too and cannot double-count victory.
        selected[-1] = False
    bonus[selected] = coefficient * np.clip(raw[selected] / scale, -clip, clip)
    return bonus
