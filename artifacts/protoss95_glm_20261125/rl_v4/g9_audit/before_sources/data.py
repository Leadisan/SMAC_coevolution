"""Torch-free data indexing; only learner tensor/checkpoint calls import torch.

Original whole-episode splitting and tensor padding remain lazily reused by the
learner. The collector's admission/hash/NPZ paths have no tensor dependency.
"""
from dataclasses import dataclass
import hashlib
import json
from pathlib import Path
import re
import sys

if __package__ in (None, ''):
    sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from rl_v4.paths import configure_runtime
configure_runtime()

import numpy as np
from rl_v3.baseline import G_ARM_SHA256
from rl_v4.admission import assert_development_source, assert_training_opening

BASE_INPUT_KEYS = ('allies', 'enemies', 'summary', 'global', 'legal', 'alive',
                  'enemy_mask', 'reset', 'valid', 'roles', 'prev_exec_action', 'prev_base_action',
                  'enemy_roles', 'protected_mask', 'self_geometry', 'ally_edges', 'enemy_edges')
INPUT_KEYS = (*BASE_INPUT_KEYS, 'latent_z')
GEOMETRY_KEYS = ('self_geometry', 'ally_edges', 'enemy_edges')
PPO_KEYS = ('actions', 'control_mask', 'old_log_prob', 'old_values', 'rewards',
            'terminated', 'truncated', 'termination_action', 'termination_mask')


@dataclass(frozen=True)
class EpisodeFile:
    path: Path
    opening: str
    seed: str
    digest: str
    teacher: str
    steps: int | None = None
    scenario: str = ''


def content_hash(path):
    digest = hashlib.sha256()
    with Path(path).open('rb') as stream:
        for block in iter(lambda: stream.read(1 << 20), b''):
            digest.update(block)
    return digest.hexdigest()


def describe_dataset(items):
    records = sorted((str(ep.path), ep.opening, getattr(ep, 'scenario', ''), ep.seed, ep.digest, ep.teacher)
                     for ep in items)
    digest = hashlib.sha256(json.dumps(records, ensure_ascii=False).encode()).hexdigest()
    return dict(episodes=len(items), fingerprint=digest, teachers=sorted({ep.teacher for ep in items}))


def discover_shards(sources):
    paths = []
    for path in map(Path, sources):
        if path.is_dir():
            episodes = sorted(path.rglob('episode.npz'))
            paths.extend(episodes if episodes else sorted(path.glob('*.npz')))
        elif path.is_file():
            paths.append(path)
        else:
            raise FileNotFoundError(path)
    if len({path.resolve() for path in paths}) != len(paths):
        raise ValueError('duplicate rollout shard path')
    return paths


def development_split(episodes, fraction, seed):
    # The learner needs Torch anyway; preserve old demo/trace transitive grouping.
    from rl_v3.data import development_split as split
    return split(episodes, fraction, seed)


def validate_actions(data, key):
    actions = data[key]
    length = len(data['valid'])
    if (length == 0 or actions.shape != (length, 5) or actions.dtype.kind not in 'iu'
            or (actions < 0).any() or (actions >= 11).any()):
        raise ValueError('malformed ' + key)
    if data['legal'].shape != (length, 5, 11) or data['alive'].shape != (length, 5):
        raise ValueError('invalid action mask or alive shape')
    if not data['valid'].all() or not np.isfinite(actions).all():
        raise ValueError('each shard must contain one unpadded episode')
    if (not np.take_along_axis(data['legal'], actions[..., None], axis=-1).all()
            or np.any((~data['alive']) & (actions != 0))):
        raise ValueError('illegal ' + key + ' or non-noop for a dead unit')


def read_inputs(source, race='protoss'):
    """Read public network inputs only; old K=0 shards receive latent_z=-1."""
    if race not in ('protoss', 'zerg'):
        raise ValueError('race must be protoss or zerg')
    keys = BASE_INPUT_KEYS
    optional = ('enemy_roles', 'protected_mask', *GEOMETRY_KEYS)
    out = {k: np.asarray(source[k]) for k in keys if k not in optional or k in source}
    shape = out['alive'].shape
    out.setdefault('enemy_roles', np.zeros(shape, np.int64))
    out.setdefault('protected_mask', np.zeros(shape, bool))
    if any(k not in out for k in GEOMETRY_KEYS):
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
    from rl_v3.data import tensor_batch as pad
    return pad(prepared, device)


def shard_files(paths, race='protoss'):
    if race not in ('protoss', 'zerg'):
        raise ValueError('unsupported race')
    items = []
    for path in map(Path, paths):
        with np.load(path, allow_pickle=False) as data:
            meta = json.loads(str(data['metadata_json'].item()))
        scenario = str(meta.get('scenario_sha256') or '')
        assert_development_source(path, meta.get('panel', ''), meta.get('sc2_seed'), scenario)
        if (meta.get('purpose') != 'training' or meta.get('race', 'protoss') != race
                or (race == 'protoss' and meta.get('g_arm_sha256') != G_ARM_SHA256)
                or (race == 'zerg' and not re.fullmatch(r'[0-9a-f]{64}', str(meta.get('expert_sha256', ''))))):
            raise ValueError('expected training-purpose shard with frozen teacher: ' + str(path))
        opening = str(meta.get('initial_state_sha256') or meta.get('opening') or '')
        seed = str(meta.get('sc2_seed', ''))
        if not opening and not seed:
            raise ValueError('missing opening and sc2_seed: ' + str(path))
        if race == 'zerg':
            assert_training_opening(path, int(seed), scenario)
        teacher = str(meta.get('g_arm_sha256', meta.get('expert_sha256', '')))
        items.append(EpisodeFile(path.resolve(), opening, seed, content_hash(path), teacher, scenario=scenario))
    return items


def save_checkpoint(*args, **kwargs):
    from rl_v4.model import save_checkpoint as save
    return save(*args, **kwargs)


def load_checkpoint(*args, **kwargs):
    from rl_v4.model import load_checkpoint as load
    return load(*args, **kwargs)
