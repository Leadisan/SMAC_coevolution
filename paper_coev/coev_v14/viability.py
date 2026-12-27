"""Check proposed *assignment* rules on every public development trajectory.

Replay holds prior commands and observations fixed. Each candidate route advances
its own clocks, latch, precedence and previous owners on that path. Changes in
actions, outcomes and the resulting state distribution require native games.
"""
from collections import defaultdict

import numpy as np

from .common import require
from .contracts import KEYS, OPS, Route, validate_rules

MIN_NEW = 8
MIN_EDIT = 4

_DISCRETE = {
    **{k: range(6) for k in ('shooters', 'joint', 'seen', 'exposed', 'stalkers',
                              'zealots', 'giants', 'attacked_by_peers')},
    **{k: range(2) for k in ('splash', 'weak', 'ready', 'edge', 'alone', 'last_attack',
                              'has_shot', 'warm', 'duo_lead','duo_cover')},
    'alive': range(1, 6), 'type': range(3), 'previous': (0, *map(int, KEYS)),
    'attack_age': range(1, 1000),
    **{k: range(5) for k in ('peers1','peers2','shared_peers')},
    **{k: range(1,1000) for k in ('since1','since2')},
}
_INTERVALS = {'hp': (0., 1.), 'minhp': (0., 1.), 'danger': (0., 2.), 'recent_loss': (0., 1.),'peer_loss':(0.,1.),
              'team_vit': (0., 5.), 'enemy_vit': (0., 5.), 'visible_share': (0., 1.)}
_BITS = 1 << np.arange(5)


def _check_ranges(plan):
    validate_rules(plan)
    for i, rule in enumerate(plan):
        for field in ('when', 'until'):
            groups = defaultdict(list)
            for term in rule[field]:
                groups[term['x']].append(term)
            for key, terms in groups.items():
                if key in _DISCRETE:
                    values = _DISCRETE[key]
                elif key in _INTERVALS:
                    lo, hi = _INTERVALS[key]
                    edges = sorted({lo, hi, *(t['v'] for t in terms if lo <= t['v'] <= hi)})
                    values = edges + [(a+b)/2 for a, b in zip(edges, edges[1:])]
                else:
                    continue
                if not any(all(OPS[t['op']](v, t['v']) for t in terms) for v in values):
                    raise ValueError(f"Rule {i+1} skill {rule['skill']} has impossible {field} "
                                     f"{terms}. {key} ranges from {min(values)} to {max(values)}. "
                                     "Correct these comparisons.")


def _state(f, need_splash):
    # V14 stores the inputs before string rounding. V12 traces are usable as a
    # diagnostic approximation except for its unrecorded enemy giant indicator.
    inputs = f.get('route_inputs')
    if inputs is None:
        require(not need_splash, 'splash predicate requires unrounded V14 route_inputs')
        inputs = dict(xy=f['pos'], vit=f['hp'], alive=np.asarray(f['hp']) > 0,
                      nearest=f['nearest'], enemy_hp=np.maximum(0., f['enemy']),
                      splash=0, types=f['types'])
    xy = np.asarray(inputs['xy'], float)
    live = np.asarray(inputs['alive'], bool)
    pts = xy[live]
    center = pts.mean(axis=0) if len(pts) else xy.mean(axis=0)
    radius = float(np.linalg.norm(pts - center, axis=1).max()) if len(pts) else 0.
    nearest = np.asarray(inputs['nearest'], np.float32)
    types = np.asarray(inputs['types'], int)
    seen = np.asarray(f['enemy']) >= 0
    shoot = (np.asarray(f['legal'])[:, None] & _BITS) > 0
    ready = shoot.any(axis=1)
    edge = (types != 1) & live & ~ready & (nearest <= np.where(types == 2, .88, .76))
    return dict(enemy_positions=np.asarray(f.get('enemy_pos',np.zeros((5,2))),float),step_idx=f['step'], xy=xy, utypes=types, vit=np.asarray(inputs['vit'], float),
                alive=live, alive_count=len(pts), live_spread=radius, centroid=center,
                nearest_en_dist=nearest, shoot=shoot, can_attack=ready, edge=edge,
                visible=seen, enemy_hp=np.asarray(inputs['enemy_hp'], np.float32),
                enemy_visible=bool(seen.any()), enemy_splash_visible=bool(inputs['splash']))


def _replay(rows, plan, lib, reference, oldkeys):
    plans = [plan] if reference is None else [plan, reference]
    need_splash = any(c['x'] == 'splash' for p in plans for q in p
                      for c in q['when'] + q['until'])
    require(all(k in KEYS for k in lib) and all(q['skill'] in lib for p in plans for q in p),
            'unknown skill in assignment replay')
    require(rows['episodes'] and not rows.get('steps', {}).get('test_eval'),
            'assignment replay needs development episodes')
    fields = ('games', 'opportunity_games', 'parallel_games', 'handoff_games', 'changed_games')
    sets = {k: {name: set() for name in fields} for k in lib}
    steps = dict.fromkeys(lib, 0)
    # State-conditioned exposure under the proposed priority, including cases
    # where insertion takes away the very old owner that it was to assist.
    lead=plan[0]['skill'] if plan else None
    exposure={}
    exact = True
    for i, e in enumerate(rows['episodes']):
        frames = e['planner_telemetry']['trace']
        require(len(frames) > 1 and not frames[-1]['commands'], 'missing terminal trace')
        last = np.zeros(5, int)
        blocked=set()
        positions=defaultdict(list)
        for t, f in enumerate(frames[:-1]):
            require(t == f['step'] and len(f['commands']) == 5, 'misaligned trace')
            exact &= 'route_inputs' in f
            state = _state(f, need_splash)
            if not t:
                routes = [Route(p, lib, state) for p in plans]
                roster=state['utypes'].tolist()
                key=('%ds%dz%dg_' % tuple(roster.count(x) for x in range(3))) + (
                    'wide' if routes[0].initial['diameter']>6 else 'tight')
            groups = routes[0].assign(state)
            for k in state['meta']['opportunities']:
                sets[k]['opportunity_games'].add(i)
            current = np.zeros(5, int)
            for k, mask in groups.items():
                steps[k] += int(mask.sum())
                positions[k].extend((t,int(a)) for a in np.flatnonzero(mask))
                sets[k]['games'].add(i)
                if len(groups) > 1:
                    sets[k]['parallel_games'].add(i)
                current[mask] = int(k)
                # Adjacent actions of the same unit switch between two learned options.
                for old in last[mask]:
                    if old and old != int(k):
                        sets[k]['handoff_games'].add(i)
                        sets[str(old)]['handoff_games'].add(i)
            if reference is not None:
                ref = routes[1].assign(state)
                if lead in groups:
                    for q in ref:
                        if np.any(groups[lead] & ref[q]):blocked.add(q)
                for k in groups.keys() | ref.keys():
                    if k not in groups or k not in ref or not np.array_equal(groups[k], ref[k]):
                        sets[k]['changed_games'].add(i)
            last = current
            commands = np.asarray(f['commands'], int)
            for rt in routes:
                rt.last = commands
        if lead is not None:
            row=exposure.setdefault(key,defaultdict(int))
            row['n']+=1
            row['new']+=int(bool(positions[lead]))
            for q in sorted(set(lib)-{lead}):
                z=positions[lead]
                old=positions[q]
                row['old'+q]+=int(bool(old))
                row['both'+q]+=int(bool(old and z))
                row['prior'+q]+=int(bool(old and z and old[0][0]<z[0][0]))
                row['close'+q]+=int(any(abs(t-u)<=4 and a!=b for t,a in z for u,b in old))
                row['displace'+q]+=int(q in blocked)
    skills = {k: dict(agent_steps=steps[k], **{name: len(ids) for name, ids in stats.items()})
              for k, stats in sets.items()}
    changed = set().union(*(sets[k]['changed_games'] for k in oldkeys))
    return dict(n=len(rows['episodes']), exact_inputs=exact, skills=skills, changed_games=len(changed),
                exposure={k:dict(v) for k,v in exposure.items()})


def measure(rows, plan, lib, reference=None):
    """Count games, assigned agent-steps, parallel play and ownership changes."""
    return _replay(rows, plan, lib, reference, lib)


def validate_new(rows, plan, lib, k):
    """Check conditions and count actual assignments after eligibility conflicts."""
    _check_ranges(plan)
    result = measure(rows, plan, lib, [q for q in plan if q['skill']!=k])
    _require_new(result, k)
    return result


def _require_new(result, k):
    skill = result['skills'][k]
    require(skill['games'] >= MIN_NEW,
            f"Skill {k} would act in {skill['games']}/{result['n']} development games "
            f"({skill['agent_steps']} agent-steps, eligible before priority in "
            f"{skill['opportunity_games']} games). Need at least {MIN_NEW}. "
            "Review entry, until, duration, assignment priority and availability of prior IDs.")


def validate_edit(rows, plan, lib, reference, oldkeys, newkey=None):
    """Ignore textual edits and count games with changed old per-unit ownership."""
    _check_ranges(plan)
    result = _replay(rows, plan, lib, reference, oldkeys)
    if newkey is not None:
        _require_new(result, newkey)
    require(result['changed_games'] >= MIN_EDIT,
            f"Old skills {oldkeys} would change owners or timing in only "
            f"{result['changed_games']}/{result['n']} development games. Need at least "
            f"{MIN_EDIT}. Change who acts or when. Target-only edits are insufficient. "
            "Check overlapping rules and the team's actual trigger coverage.")
    return result
