"""Whole-game data adapters with the existing sealed-panel admission rules.

No historical source is edited. The process-local paths redirect installed by
rl_v4.paths runs before the old data module's import-time cache configuration.
"""
from pathlib import Path
import sys

if __package__ in (None, ''):
    sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from rl_v4.paths import configure_runtime
configure_runtime()

import numpy as np
from rl_v3 import data as _legacy

INPUT_KEYS = (*_legacy.INPUT_KEYS, 'latent_z')
PPO_KEYS = _legacy.PPO_KEYS
EpisodeFile = _legacy.EpisodeFile
content_hash = _legacy.content_hash
describe_dataset = _legacy.describe_dataset
discover_shards = _legacy.discover_shards
validate_actions = _legacy.validate_actions
development_split = _legacy.development_split
assert_development_source = _legacy.assert_development_source


def read_inputs(source, race='protoss'):
    """Read public network inputs only; old K=0 shards receive latent_z=-1."""
    if race not in ('protoss', 'zerg'):
        raise ValueError('race must be protoss or zerg')
    keys = _legacy.INPUT_KEYS
    optional = ('enemy_roles', 'protected_mask', *_legacy.GEOMETRY_KEYS)
    out = {k: np.asarray(source[k]) for k in keys if k not in optional or k in source}
    shape = out['alive'].shape
    out.setdefault('enemy_roles', np.zeros(shape, np.int64))
    out.setdefault('protected_mask', np.zeros(shape, bool))
    if any(k not in out for k in _legacy.GEOMETRY_KEYS):
        from rl_v3.features import geometry_features
        out.update(geometry_features(out, race=race))
    out['latent_z'] = (np.asarray(source['latent_z']) if 'latent_z' in source
                       else np.full(out['valid'].shape, -1, np.int64))
    if out['latent_z'].shape != out['valid'].shape or out['latent_z'].dtype.kind not in 'iu':
        raise ValueError('one integer latent_z is required per decision')
    out['latent_z'] = out['latent_z'].astype(np.int64)
    return out


def tensor_batch(episodes, device='cpu'):
    """Pad complete sequences, retaining the exact recorded per-step latent."""
    prepared = []
    for episode in episodes:
        item = dict(episode)
        item.setdefault('latent_z', np.full(np.asarray(item['valid']).shape, -1, np.int64))
        prepared.append(item)
    return _legacy.tensor_batch(prepared, device)


def shard_files(paths, race='protoss'):
    items = _legacy.shard_files(paths, race=race)
    if race == 'zerg':
        from zerg_rl.data import assert_training_opening
        for item in items:
            assert_training_opening(item.path, int(item.seed), item.scenario)
    return items


def save_checkpoint(*args, **kwargs):
    from rl_v4.model import save_checkpoint as save
    return save(*args, **kwargs)


def load_checkpoint(*args, **kwargs):
    from rl_v4.model import load_checkpoint as load
    return load(*args, **kwargs)
