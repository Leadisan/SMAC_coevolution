"""Deterministic decisions on the public state of the first executable assignment."""
from math import isfinite

MODES = ('direct', 'skip', 'delay', 'single', 'focus', 'delay_single')
_TEAM = ('t', 'diameter', 'stalkers', 'zealots', 'giants', 'alive', 'radius', 'exposed',
         'shooters', 'joint', 'minhp', 'seen', 'splash', 'weak', 'contact_age',
         'team_vit', 'enemy_vit', 'visible_share', 'pair_gap', 'secondary_gap', 'primary_vit', 'lead_vit')
_AGGREGATE = {'danger': min, 'hp': min, 'nearest_ally': min, 'ready': sum,
              'recent_loss': max, 'warm': sum}
FEATURES = (*_TEAM, 'eligible', *_AGGREGATE)


def observation(values, ids):
    """Reduce over live, still unassigned candidates, before limits or sorting."""
    if not len(ids):
        raise ValueError('router called without candidates')
    f = {k: float(values[k]) for k in _TEAM}
    f['eligible'] = float(len(ids))
    for k, aggregate in _AGGREGATE.items():
        f[k] = aggregate(float(values[k][i]) for i in ids)
    if not all(isfinite(v) for v in f.values()):
        raise ValueError('invalid public router inputs')
    return f


def validate(router):
    """Only the data representation produced by a fitted tree is executable."""
    if isinstance(router, dict):
        if set(router) == {'mode'} and router['mode'] in MODES:
            return True
        if (set(router) == {'feature', 'cut', 'left', 'right'}
                and router['feature'] in FEATURES
                and type(router['cut']) in (int, float) and isfinite(router['cut'])):
            return validate(router['left']) and validate(router['right'])
    raise ValueError('invalid routing tree')


def choose(router, features):
    validate(router)
    while 'mode' not in router:
        value = features.get(router['feature'])
        if value is None or not isfinite(value):
            raise ValueError('invalid routing input')
        router = router['left'] if value <= router['cut'] else router['right']
    return router['mode']
