"""Shared frozen-case and paired-evaluation contract. No simulator imports."""
import copy
import hashlib
import json
import re
from pathlib import Path


def digest(obj):
    return hashlib.sha256(json.dumps(obj, sort_keys=True, separators=(',', ':'), allow_nan=False).encode()).hexdigest()


def save_json(path, obj):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + '.tmp')
    tmp.write_text(json.dumps(obj, indent=2, sort_keys=True, allow_nan=False))
    tmp.replace(path)


def initial_state_hash(env):
    """Hash ordered slots, never transient SC2 tags. Includes both teams."""
    initial = {}
    for side, units in [('ally', env.agents), ('enemy', env.enemies)]:
        initial[side] = [dict(unit_type=int(u.unit_type), x=float(u.pos.x), y=float(u.pos.y),
                              health=float(u.health), shield=float(u.shield), energy=float(u.energy),
                              weapon_cooldown=float(u.weapon_cooldown)) for _, u in sorted(units.items())]
    return digest(initial)


def case_to_spec(case):
    if 'reset_config' not in case:
        return case
    c = case['reset_config']
    from .config import RACE_META
    rare_unit = RACE_META.get(case['race'], {}).get('rare_unit', '')
    ally_team = list(c['team_gen']['ally_team'])
    return dict(
        ally_team=ally_team,
        enemy_team=list(c['team_gen']['enemy_team']),
        ally_start_positions=c['ally_start_positions']['item'],
        enemy_start_positions=c['enemy_start_positions']['item'],
        meta={
            'race': case['race'],
            'regime': case.get('suite', 'in_dist'),
            'spawn_kind': case['geometry'],
            'rare_count': sum(1 for u in ally_team if u == rare_unit),
        },
        case_id=case['case_id'],
        seed=case['seed'],
    )


def assert_paired(a, b):
    left, right = a['episodes'], b['episodes']
    if not left or len(left) != len(right):
        raise ValueError('Incomplete paired panel')
    seen = set()
    for x, y in zip(left, right):
        key = x.get('case_id')
        h = x.get('initial_state_hash', '')
        if not key or key in seen or not re.fullmatch('[0-9a-f]{64}', h):
            raise ValueError('Missing/duplicate case or initial_state_hash')
        seen.add(key)
        if any(x.get(k) != y.get(k) for k in ('case_id', 'seed', 'initial_state_hash')):
            raise ValueError(f'Initial-state paired mismatch: {key}')
        if not x.get('strict_restart') or not y.get('strict_restart'):
            raise ValueError('Paired inference requires strict_restart')


def paired_stats(a, b):
    from .vec_env import exact_mcnemar
    assert_paired(a, b)
    return exact_mcnemar([int(e['won']) for e in a['episodes']], [int(e['won']) for e in b['episodes']])


def validate_panel(panel):
    cases = panel.get('cases', [])
    if not cases or panel.get('sha256') != digest(cases):
        raise ValueError('Frozen panel checksum mismatch/empty panel')
    seen = set()
    for c in cases:
        identity = {k: c[k] for k in ('race', 'study', 'suite', 'seed', 'geometry', 'reset_config')}
        if c['case_id'] != digest(identity) or c['case_id'] in seen:
            raise ValueError('Case identity mismatch/duplicate')
        seen.add(c['case_id'])
    return panel
