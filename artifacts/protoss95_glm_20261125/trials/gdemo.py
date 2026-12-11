"""Pure demonstrations of the frozen deployment G (arm k_kiteafter) for imitation learning and regression.

  gdemo.py gen                        create the two opening manifests from a fresh training seed range
  gdemo.py collect <nat|hard> <workers>   play G on every opening, write shards under data_g_demo/<subset>/
  gdemo.py check <count> <seed>       re-play <count> random collected games with the frozen runner (run.py play,
                                      arm k_kiteafter) and compare every command of every beat
  gdemo.py stats                      win rate, mean beats and disk use of both subsets

Only G is used here. Every run verifies the frozen arm's module, variant and source hashes before playing.
Seeds: natural openings 320000000..320003999; the hard subset is filtered from 320100000..320123999
(at least three Stalkers and a scattered spawn, the trials/enrich.py criteria) and takes the first 4000.
Every seed drawn is written to used_seeds.json so no later panel can reuse it.
"""
import argparse
import json
import random
import shutil
import subprocess
import sys
import traceback
from concurrent.futures import ProcessPoolExecutor
from itertools import combinations
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
STUDY = HERE.parent
ROOT = STUDY.parents[1]
sys.dont_write_bytecode = True
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(STUDY / 'skills'))
import run  # noqa: E402
from bridge.scenarios import generate_manifest, validate_manifest, digest  # noqa: E402

n = run.n
OLD = ROOT / 'artifacts/dual_track_20261122/protoss'
ARM = 'k_kiteafter'
MODULE = 'artifacts/protoss95_glm_20261125/skills/support14.py'
VARIANT = 'hold=on|p_f_len=64|enroute=always|hold_muster=on|contact=1|combat=kite'
DATA = STUDY / 'data_g_demo'
SHARD = 25
BEATS = ('ally', 'enemy', 'legal', 'dist', 'reach', 'limit', 'flags', 'move', 'base', 'exec', 'beat', 'phase')
TYPES = {'zealot': 73, 'stalker': 74, 'colossus': 4}
SUBSETS = dict(nat=dict(name='gdemo_nat', count=4000, seed=320000000),
               hard=dict(name='gdemo_hard', count=4000, seed=320100000, draw=24000, min_stalkers=3))


def frozen():
    """The collected policy is exactly the frozen arm; refuse to run if the arm or its files changed."""
    arm = n.read(n.arm_path(ARM))
    assert arm['variant'] == VARIANT and arm['module'] == MODULE, ('frozen arm differs', arm['module'], arm['variant'])
    n.verify(arm['sources'])
    return arm


def taken():
    used = set(json.loads((HERE / 'used_seeds.json').read_text()))
    for p in (HERE / 'manifests').glob('*.json'):
        used.update(e['sc2_seed'] for e in n.read(p)['episodes'])
    return used


def scattered(record):
    c = record['episode_config']
    pos = c['ally_start_positions']['item']
    return max((np.linalg.norm(np.subtract(a, b)) for a, b in combinations(pos, 2)), default=0.) > 6.0


def gen():
    config = n.read(OLD / 'manifests' / 'learn.json')['env_args']
    used = taken()
    spec = SUBSETS['nat']
    m = generate_manifest(config, spec['count'], spec['seed'])
    validate_manifest(m)
    assert not {e['sc2_seed'] for e in m['episodes']} & used, 'natural range overlaps a used seed'
    n.write(n.manifest(spec['name']), m)
    spec = SUBSETS['hard']
    m = generate_manifest(config, spec['draw'], spec['seed'])
    assert not {e['sc2_seed'] for e in m['episodes']} & used, 'hard range overlaps a used seed'
    keep = [e for e in m['episodes']
            if e['episode_config']['team_gen']['ally_team'].count('stalker') >= spec['min_stalkers'] and scattered(e)]
    assert len(keep) >= spec['count'], ('not enough hard openings drawn', len(keep))
    keep = keep[:spec['count']]
    body = dict(version=1, seed=spec['seed'], env_args=m['env_args'], episodes=keep)
    hard = dict(body, sha256=digest(body))
    validate_manifest(hard)
    n.write(n.manifest(spec['name']), hard)
    used.update(e['sc2_seed'] for e in generate_manifest(config, SUBSETS['nat']['count'], SUBSETS['nat']['seed'])['episodes'])
    used.update(e['sc2_seed'] for e in m['episodes'])       # the whole drawn range stays reserved
    (HERE / 'used_seeds.json').write_text(json.dumps(sorted(used)))
    print('gen: %s -> %d natural openings (seeds %d..%d); %s -> %d hard openings drawn from %d seeds %d..%d; %d matching in total'
          % (SUBSETS['nat']['name'], SUBSETS['nat']['count'], SUBSETS['nat']['seed'],
             SUBSETS['nat']['seed'] + SUBSETS['nat']['count'] - 1, SUBSETS['hard']['name'], len(keep), spec['draw'],
             spec['seed'], spec['seed'] + spec['draw'] - 1,
             sum(1 for e in generate_manifest(config, spec['draw'], spec['seed'])['episodes']
                 if e['episode_config']['team_gen']['ally_team'].count('stalker') >= spec['min_stalkers'] and scattered(e))))


class Recorder:
    """The frozen deployment G, plus a per-beat record of the public state it saw and the orders it gave."""
    telemetry = {}

    def __init__(self):
        import support14
        self.inner = support14.TeamPolicy(VARIANT)
        self.rows = []

    def act(self, payload, base_actions):
        import opening_config
        state = payload['state']
        orders = [int(a) for a in self.inner.act(payload, base_actions)]
        legal = np.stack([np.asarray(self.match.env.get_avail_agent_actions(i), bool) for i in range(5)])
        assert legal[np.arange(5), orders].all()
        self.rows.append(dict(state=state, orders=orders, legal=legal,
                              phase={'muster': 0, 'combat': 1}.get(opening_config.STATE.get('phase'), -1)))
        return orders


def pack(row):
    s = row['state']
    ally = np.zeros((5, 9), np.float32)
    enemy = np.zeros((5, 7), np.float32)
    dist = np.zeros((5, 5), np.float32)
    reach = np.zeros((5, 5), np.float32)
    flags = np.zeros((5, 5), np.uint8)
    limit = np.zeros(5, np.float32)
    move = np.full((5, 4, 2), np.nan, np.float16)
    for a, u in s['allies'].items():
        i = int(a[1:])
        cd = u.get('weapon_cooldown_loops')
        ally[i] = [u['unit_type_id'], *u['position'], u['health'], u['shield'], -1. if cd is None else cd,
                   1. if u['alive'] else 0., u.get('energy') or 0., u.get('radius') or 0.]
    for e, v in s['visible_enemies'].items():
        enemy[int(e[1:])] = [v['unit_type_id'], *v['position'], v['health'], v['shield'], 1., v.get('radius') or 0.]
    for a, rel in s.get('relations', {}).items():
        i = int(a[1:])
        for e, r in rel.items():
            j = int(e[1:])
            dist[i, j] = r['distance']
            reach[i, j] = r.get('native_weapon_range') or 0.
            limit[i] = r.get('smac_attack_distance_limit') or 0.
            flags[i, j] = ((1 if r['in_weapon_range'] else 0) | (2 if r['in_enemy_weapon_range'] else 0)
                           | (4 if r['smac_attack_available'] else 0))
    for a, cands in s.get('movement_candidates', {}).items():
        for mid, m in cands.items():
            move[int(a[1:]), int(mid) - 2] = m['destination']
    return dict(ally=ally, enemy=enemy, legal=row['legal'].astype(np.uint8), dist=dist, reach=reach, limit=limit,
                flags=flags, move=move, base=np.array(row['orders'], np.int8), exec=np.array(row['orders'], np.int8),
                beat=np.int16(200 - s['steps_remaining']), phase=np.int8(row['phase']))


def play(scenario, env_args, folder, team):
    """One game through the same in-process match the rollout workers use."""
    sys.path.insert(0, str(ROOT / 'artifacts/route_return_v2_20261119/evaluation'))
    from evaluate import previous_helpers
    previous_helpers()
    sys.path.insert(0, str(n.BASE / 'runtime'))
    from team_match import TeamMatch
    from timing_runtime import CONTRACT, make_policy
    match = TeamMatch(scenario, env_args, folder, n.read(CONTRACT), make_policy('K1'), plan='injured',
                      rng_seed=scenario['sc2_seed'])
    match.team = team
    team.match = match
    try:
        while not match.done:
            match.step()
        return match.finish(folder / 'episode.SC2Replay')
    finally:
        match.close()


def one(record, env_args, tmp, log):
    folder = tmp / str(record['sc2_seed'])
    folder.mkdir(parents=True, exist_ok=True)
    team = Recorder()
    try:
        ep = play(record, env_args, folder, team)
    except BaseException:
        with log.open('a') as f:
            traceback.print_exc(file=f)
        return None
    finally:
        shutil.rmtree(folder, ignore_errors=True)
    beats = [pack(r) for r in team.rows]
    assert all((b['exec'] == b['base']).all() for b in beats)
    stack = lambda key: np.stack([b[key] for b in beats])
    c = record['episode_config']
    return dict(len=np.int32(len(beats)), seed=np.int64(record['sc2_seed']), sha=np.str_(record['sha256']),
                outcome=np.str_(ep['outcome']), reward=np.float32(ep.get('reward') or 0.),
                dead_allies=np.int8(ep['info'].get('dead_allies', -1)), dead_enemies=np.int8(ep['info'].get('dead_enemies', -1)),
                beat_of_last=np.int16(beats[-1]['beat']), roster=np.array([c['team_gen']['ally_team'].count(t) for t in ('zealot', 'stalker', 'colossus')], np.int8),
                spawn_ally=np.array(c['ally_start_positions']['item'], np.float32).reshape(5, 2),
                spawn_enemy=np.array(c['enemy_start_positions']['item'], np.float32).reshape(5, 2),
                dispersed=np.uint8(scattered(record)),
                **{key: stack(key) for key in ('ally', 'enemy', 'legal', 'dist', 'reach', 'limit', 'flags', 'move', 'base', 'exec', 'beat', 'phase')})


def worker(job):
    subset, wid, env_args, episodes = job
    frozen()
    import support14
    from confirmation import reuse
    out = DATA / subset
    out.mkdir(parents=True, exist_ok=True)
    tmp = HERE / 'tmp' / ('gdemo_%s_%d' % (subset, wid))
    tmp.mkdir(parents=True, exist_ok=True)
    log = tmp / 'error.log'
    failed = []
    with reuse():
        for start in range(0, len(episodes), SHARD):
            target = out / ('part_%02d_%03d.npz' % (wid, start // SHARD))
            if target.exists():
                continue
            games = []
            for record in episodes[start:start + SHARD]:
                g = one(record, env_args, tmp, log)
                if g is None:
                    failed.append(record['sc2_seed'])
                else:
                    games.append(g)
            if games:
                data = {key: np.array([g[key] for g in games]) for key in games[0] if key not in BEATS}
                data.update({key: np.concatenate([g[key] for g in games]) for key in BEATS})
                with open(target.with_suffix('.tmp'), 'wb') as f:
                    np.savez_compressed(f, **data)
                target.with_suffix('.tmp').replace(target)
    return subset, wid, len(episodes), failed


def shards(subset):
    return sorted((DATA / subset).glob('part_*.npz'))


def game(subset, name, k):
    with np.load(DATA / subset / name) as z:
        g = {key: z[key] for key in z.files}
    off = int(g['len'][:k].sum())
    end = off + int(g['len'][k])
    return {key: (v[off:end] if key in BEATS else v[k]) for key, v in g.items()}


def collect(subset, workers, limit=0, tag=''):
    frozen()
    manifest = n.read(n.manifest(SUBSETS[subset]['name']))
    episodes = manifest['episodes'][:limit] if limit else manifest['episodes']
    folder = subset + tag
    size = -(-len(episodes) // workers)
    jobs = [(folder, w, manifest['env_args'], episodes[w * size:(w + 1) * size]) for w in range(workers)]
    jobs = [j for j in jobs if j[3]]
    failed = []
    with ProcessPoolExecutor(len(jobs)) as pool:
        for sub, wid, count, bad in pool.map(worker, jobs):
            failed += bad
            print('worker %02d (%s): %d openings, %d failed' % (wid, sub, count, len(bad)), flush=True)
    print('collect %s: %d shards, %d games, failed seeds: %s' % (folder, len(shards(folder)), count_games(folder), failed))
    return failed


def count_games(subset):
    total = 0
    for p in shards(subset):
        with np.load(p) as z:
            total += len(z['len'])
    return total


def check(count, seed, subsets):
    """Re-play random collected games with the frozen runner and compare every command of every beat."""
    frozen()
    import lib
    rng = random.Random(seed)
    pool = [(subset, p.name, k) for subset in subsets for p in shards(subset) for k in range(np.load(p)['len'].size)]
    pick = rng.sample(pool, count)
    config = n.read(OLD / 'manifests' / 'learn.json')['env_args']
    records, stored = [], []
    # The opening of a collected game is its record in the subset's manifest (the k-th draw of that manifest);
    # it is NOT what a one-episode manifest would give for the same sc2_seed.
    source = {subset: {e['sc2_seed']: e for e in n.read(n.manifest(SUBSETS[subset.split('_')[0]]['name']))['episodes']}
              for subset in subsets}
    for subset, name, k in pick:
        g = game(subset, name, k)
        rec = source[subset][int(g['seed'])]
        assert rec['sha256'] == str(g['sha']), 'collected opening differs from its manifest record'
        records.append(rec)
        stored.append((subset, g))
    body = dict(version=1, seed=int(records[0]['sc2_seed']), env_args=config, episodes=records)
    manifest = dict(body, sha256=digest(body))
    validate_manifest(manifest)
    n.write(n.manifest('gdemo_chk'), manifest)
    subprocess.run([sys.executable, str(HERE / 'run.py'), 'play', 'gdemo_chk', ARM, '20', '1', str(count)], check=True, cwd=HERE)
    lines, diff_total = [], 0
    for i, (subset, g) in enumerate(stored, 1):
        rows = lib.game('gdemo_chk', ARM, i)['rows']
        rerun = [r['actions'] for r in rows]
        mine = g['exec'].tolist()
        diff = 0 if len(rerun) == len(mine) else max(len(rerun), len(mine))
        diff += sum(1 for a, b in zip(rerun, mine) for x, y in zip(a, b) if x != y)
        diff_total += diff
        lines.append('check %2d/%d: %-4s seed %d  %d beats  rerun %d beats  commands differing: %d  %s'
                     % (i, count, subset, int(g['seed']), len(mine), len(rerun), diff, 'IDENTICAL' if diff == 0 else 'MISMATCH'))
    lines.append('consistency check: %d games, %d beats, %d commands differ (frozen runner via run.py play vs. the sampler\'s G)'
                 % (count, sum(len(g['exec']) for _, g in stored), diff_total))
    text = '\n'.join(lines)
    print(text)
    (DATA / 'consistency_check.txt').write_text(text + '\n')
    shutil.rmtree(HERE / 'games' / 'gdemo_chk', ignore_errors=True)
    n.manifest('gdemo_chk').unlink()
    print('temporary check games and manifest removed')
    assert diff_total == 0, 'sampler differs from the frozen arm'


def stats():
    total_bytes = 0
    for subset in SUBSETS:
        wins = n_games = beats = draws = 0
        for p in shards(subset):
            with np.load(p) as z:
                o = [str(x) for x in z['outcome']]
                wins += o.count('win')
                draws += sum(x not in ('win', 'loss') for x in o)
                n_games += len(o)
                beats += int(z['len'].sum())
            total_bytes += p.stat().st_size
        size = sum(p.stat().st_size for p in (DATA / subset).glob('*.*'))
        print('%-4s games %d  wins %d  win rate %.2f%%  non-win %d (draws/timeouts %d)  mean beats %.1f  disk %.1f MB'
              % (subset, n_games, wins, 100. * wins / max(1, n_games), n_games - wins, draws, beats / max(1, n_games), size / 1e6))
    free = shutil.disk_usage(STUDY).free
    print('data_g_demo total %.1f MB; free space on this disk %.2f GB' % (sum(p.stat().st_size for p in DATA.rglob('*.*')) / 1e6, free / 1e9))


if __name__ == '__main__':
    cmd = sys.argv[1]
    if cmd == 'gen':
        gen()
    if cmd == 'collect':
        collect(sys.argv[2], int(sys.argv[3]), int(sys.argv[4]) if len(sys.argv) > 4 else 0, sys.argv[5] if len(sys.argv) > 5 else '')
    if cmd == 'check':
        check(int(sys.argv[2]), int(sys.argv[3]), sys.argv[4].split(',') if len(sys.argv) > 4 else list(SUBSETS))
    if cmd == 'stats':
        stats()
