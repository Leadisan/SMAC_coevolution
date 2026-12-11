"""Torch-free public relative pooling shared by exploration and entry diagnostics."""
import numpy as np


def _statistics(values, mask, axes):
    values = np.asarray(values, np.float64)
    mask = np.asarray(mask, bool)
    axes = (axes,) if isinstance(axes, int) else axes
    axes = tuple(axis % mask.ndim for axis in axes)
    clean = np.where(mask[..., None], values, 0.)
    if not np.isfinite(clean).all():
        raise ValueError('nonfinite public geometry in an unmasked entity')
    count = mask.sum(axis=axes, keepdims=False)[..., None]
    mean = clean.sum(axis=axes) / np.maximum(count, 1)
    second = np.square(clean).sum(axis=axes) / np.maximum(count, 1)
    std = np.sqrt(np.maximum(second - np.square(mean), 0.))
    return np.concatenate((mean, std), axis=-1)


def public_relative_features(frame):
    """Encode one frame or [...,5,*] frames into a permutation invariant vector.

    Alive and enemy_mask are the only visibility selectors; masked NaNs are
    ignored. Friendly self-edges are excluded. Output dimension is 34 Protoss,
    46 Zerg (self fields 8:, all five ally edges, enemy edges except legal_attack).
    """
    live = np.asarray(frame['alive'], bool)
    seen = np.asarray(frame['enemy_mask'], bool)
    valid = np.asarray(frame.get('valid', np.ones(live.shape[:-1], bool)), bool)
    live = live & valid[..., None]
    seen = seen & valid[..., None]
    if live.shape[-1:] != (5,) or seen.shape != live.shape:
        raise ValueError('expected aligned five-unit alive and enemy masks')
    geometry = np.asarray(frame['self_geometry'])
    allies = np.asarray(frame['ally_edges'])
    enemies = np.asarray(frame['enemy_edges'])
    if geometry.shape[:-1] != live.shape or geometry.shape[-1] not in (13, 16):
        raise ValueError('expected schema-3 self geometry')
    if allies.shape != (*live.shape, 5, 5) or enemies.shape[:-1] != (*live.shape, 5):
        raise ValueError('invalid schema-3 relative edges')
    if enemies.shape[-1] != (11 if geometry.shape[-1] == 16 else 8):
        raise ValueError('inconsistent race geometry')
    own_pair = live[..., :, None] & live[..., None, :] & ~np.eye(5, dtype=bool)
    enemy_pair = live[..., :, None] & seen[..., None, :]
    edge_columns = [i for i in range(enemies.shape[-1]) if i != 5]
    return np.concatenate((
        _statistics(geometry[..., 8:], live, -1),
        _statistics(allies, own_pair, (-2, -1)),
        _statistics(enemies[..., edge_columns], enemy_pair, (-2, -1)),
    ), axis=-1).astype(np.float32)

