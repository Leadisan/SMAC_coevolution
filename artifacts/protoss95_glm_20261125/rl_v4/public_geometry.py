"""Torch-free public relative pooling, public-relative-v1 (unchanged G-7 ABI).

Exact index map (mean indices / population-std indices):
  Protoss self_geometry[8:13]:
    0/5 ready_4; 1/6 ready_8; 2/7 cooldown_32;
    3/8 centroid_dx; 4/9 centroid_dy.
  Protoss ally_edges[0:5]:
    10/15 dx_16; 11/16 dy_16; 12/17 distance_16;
    13/18 collision_margin_4; 14/19 same_type.
  Protoss enemy_edges[[0,1,2,3,4,6,7]]:
    20/27 dx_16; 21/28 dy_16; 22/29 distance_16;
    23/30 own_range_margin_8; 24/31 enemy_range_margin_8;
    25/32 hold_range_band; 26/33 approach_cosine.
  Zerg self_geometry[8:16]:
    0/8 ready_4; 1/9 ready_8; 2/10 cooldown_32;
    3/11 centroid_dx; 4/12 centroid_dy; 5/13 own_baneling;
    6/14 nearest_enemy_blast_margin; 7/15 hydra_native_ring.
  Zerg ally_edges[0:5]:
    16/21 dx_16; 17/22 dy_16; 18/23 distance_16;
    19/24 collision_margin_4; 20/25 same_type.
  Zerg enemy_edges[[0,1,2,3,4,6,7,8,9,10]]:
    26/36 dx_16; 27/37 dy_16; 28/38 distance_16;
    29/39 own_range_margin_8; 30/40 enemy_range_margin_8;
    31/41 hold_range_band; 32/42 approach_cosine;
    33/43 enemy_baneling; 34/44 blast_margin; 35/45 hydra_native_ring.

Mean/std use only live units or live-visible pairs; ally edges are ordered
distinct pairs. No support => both statistics zero. Std uses ddof=0. Scales
are already applied by the source feature builder, not by this pooling layer.
See feature_index(race) for each field's exact source, scale and interpretation.
"""
import numpy as np

SCHEMA = 'public-relative-v1'
_SELF = (
    (8, 'ready_4', '己方冷却已知且 <=4 loops 的标志；均值为该类存活单位比例'),
    (9, 'ready_8', '己方冷却已知且 <=8 loops 的标志；均值为该类存活单位比例'),
    (10, 'cooldown_32', '己方已知冷却 loops/32；未知记 0'),
    (11, 'centroid_dx', '(存活己方质心 x - 本单位 x)/16'),
    (12, 'centroid_dy', '(存活己方质心 y - 本单位 y)/16'),
)
_SELF_ZERG = (
    (13, 'own_baneling', '本单位是爆虫的标志；均值为存活己方爆虫比例'),
    (14, 'nearest_enemy_blast_margin', '对可见敌爆虫取 min((中心距-2.2-己方半径)/8)，未见爆虫为 1；旧构造器的非爆虫占位 1 可能使上端截到 1'),
    (15, 'hydra_native_ring', '本单位是刺蛇且存在可见敌人在中心距 (5,6.25] 内的标志'),
)
_ALLY = (
    (0, 'dx_16', '(列友军 x - 行友军 x)/16'),
    (1, 'dy_16', '(列友军 y - 行友军 y)/16'),
    (2, 'distance_16', '友军两两中心距离/16'),
    (3, 'collision_margin_4', '(友军中心距离-双方碰撞半径之和)/4'),
    (4, 'same_type', '这对友军同兵种的标志'),
)
_ENEMY = (
    (0, 'dx_16', '(敌方 x - 我方 x)/16'),
    (1, 'dy_16', '(敌方 y - 我方 y)/16'),
    (2, 'distance_16', '敌我中心距离/16'),
    (3, 'own_range_margin_8', '(敌我中心距离-己方武器射程-双方碰撞半径之和)/8；<=0 为几何范围内'),
    (4, 'enemy_range_margin_8', '(敌我中心距离-敌方兵种静态武器射程-双方碰撞半径之和)/8；不是隐藏敌方冷却'),
    (6, 'hold_range_band', '原生动作中心距门槛 <= 中心距 <= 己方武器射程加双方半径之和的标志'),
    (7, 'approach_cosine', '敌人上拍可见位移与其上拍位置指向我方当前位置的余弦；无历史或零位移记 0'),
)
_ENEMY_ZERG = (
    (8, 'enemy_baneling', '该可见敌人是爆虫的标志；所有存活友军-可见敌军对上池化'),
    (9, 'blast_margin', '(敌我中心距离-2.2-己方半径)/8；对所有可见敌人计算，不仅敌爆虫'),
    (10, 'hydra_native_ring', '该对中我方为刺蛇且敌方中心距处于 (5,6.25] 的标志'),
)


def feature_index(race='protoss'):
    """Return one immutable-schema description per output index, no hidden data."""
    if race not in ('protoss', 'zerg'):
        raise ValueError('race must be protoss or zerg')
    rows = []
    sources = (('self_geometry', _SELF + (_SELF_ZERG if race == 'zerg' else ())),
               ('ally_edges', _ALLY),
               ('enemy_edges', _ENEMY + (_ENEMY_ZERG if race == 'zerg' else ())))
    for source, fields in sources:
        for statistic in ('mean', 'std'):
            for column, name, meaning in fields:
                rows.append(dict(index=len(rows), source=source, column=column,
                                 statistic=statistic, name=name, meaning=meaning))
    return rows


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

