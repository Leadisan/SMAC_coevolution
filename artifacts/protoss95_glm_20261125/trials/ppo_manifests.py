"""PPO opening manifests for the next stage, isolated from every seed the study has used.

  ppo_manifests.py gen        write the three manifests, register every seed drawn, run the isolation assertions
  ppo_manifests.py check      the isolation assertions only
  ppo_manifests.py baseline   frozen G's result on ppo_dev_eval (after the games were played) -> trials/ppo_dev_eval_baseline.json

Manifests (trials/manifests/):
  ppo_train_nat.json    10,000 natural openings, sc2 seeds 330000000..330009999.
                        Built as 40 blocks of 250, block c generated from base seed 330000000 + 250 c, so that
                        `rollout.py --opening-seed <base> --episodes 250` replays exactly block c. A manifest
                        episode is (sc2 seed, sampled roster and spawn): the sampling follows the base seed, so a
                        slice of a large manifest is NOT reproduced by its own sc2 seeds. ppo_train_nat.layout.json
                        lists the blocks.
  ppo_train_hard.json   10,000 openings with at least three Stalkers and a scattered spawn (the trials/enrich.py
                        criteria): the first 10,000 matches among 60,000 natural draws from 331000000. The whole
                        drawn range 331000000..331059999 stays reserved. Filtered, so it can only be sampled
                        through a manifest interface.
  ppo_dev_eval.json     300 fixed openings for tracking PPO generations (never for acceptance): 200 natural from
                        335000000, then 100 hard-subgroup openings, the first 100 matches among 2,000 draws from
                        335001000. Indices 1..200 are natural, 201..300 hard.
"""
import json
import sys
from itertools import combinations
from pathlib import Path

HERE = Path(__file__).resolve().parent
STUDY = HERE.parent
sys.dont_write_bytecode = True
sys.path.insert(0, str(HERE))
import run  # noqa: E402
from bridge.scenarios import generate_manifest, validate_manifest, digest  # noqa: E402

n = run.n
CONFIG = n.read(run.OLD / 'manifests' / 'learn.json')['env_args']
LEGACY_RL = (310000000, 319999999)                 # rollouts of the earlier residual-policy study
NAT = dict(name='ppo_train_nat', count=10000, seed=330000000, block=250)
HARD = dict(name='ppo_train_hard', count=10000, seed=331000000, draw=60000)
DEV = dict(name='ppo_dev_eval', natural=200, seed=335000000, hard=100, hard_seed=335001000, hard_draw=2000)
NEW = (NAT['name'], HARD['name'], DEV['name'])
RESERVED = [(HARD['seed'], HARD['seed'] + HARD['draw'] - 1), (DEV['hard_seed'], DEV['hard_seed'] + DEV['hard_draw'] - 1)]
PLANNED = [(NAT['seed'], NAT['seed'] + NAT['count'] - 1), (DEV['seed'], DEV['seed'] + DEV['natural'] - 1)] + RESERVED


def scattered(record):
    pos = record['episode_config']['ally_start_positions']['item']
    return max((a[0] - b[0]) ** 2 + (a[1] - b[1]) ** 2 for a, b in combinations(pos, 2)) > 36.


def is_hard(record):
    return record['episode_config']['team_gen']['ally_team'].count('stalker') >= 3 and scattered(record)


def combine(seed, episodes):
    """One valid manifest out of episode records; indices renumbered by position."""
    body = dict(version=1, seed=seed, env_args=CONFIG, episodes=[dict(e, index=i) for i, e in enumerate(episodes)])
    manifest = dict(body, sha256=digest(body))
    validate_manifest(manifest)
    return manifest


def seeds_of(manifest):
    return {e['sc2_seed'] for e in manifest['episodes']}


def manifest(name):
    return n.read(n.manifest(name))


def historical():
    """Every seed the study used before this stage, by named set."""
    frozen = sorted({panel for path in sorted((HERE / 'freezes').glob('final*.json')) for panel in n.read(path)['panels']})
    named = {'dev1-5': ['dev%d' % i for i in range(1, 6)], 'sh1,sh2': ['sh1', 'sh2'], 'nat1': ['nat1'],
             'final1-5': frozen, 'data_g_demo': ['gdemo_nat', 'gdemo_hard']}
    sets = {}
    claimed = {name for names in named.values() for name in names}
    for label, names in named.items():
        sets[label] = set().union(*(seeds_of(manifest(name)) for name in names)) if names else set()
    evaluation = set()
    for path in sorted(STUDY.glob('rl_v3/runs/eval_bc_g8k*/p*/manifest.json')):
        evaluation |= {e['sc2_seed'] for e in json.loads(path.read_text())['episodes']}
    sets['eval_bc_g8k'] = evaluation | {327700000}
    others = [p for p in sorted((HERE / 'manifests').glob('*.json')) if p.stem not in claimed and p.stem not in NEW and 'episodes' in json.loads(p.read_text())]
    sets['other panels'] = set().union(*({e['sc2_seed'] for e in json.loads(p.read_text())['episodes']} for p in others)) if others else set()
    return sets


def registered():
    return set(json.loads((HERE / 'used_seeds.json').read_text()))


def check(verbose=True):
    new = {name: manifest(name) for name in NEW}
    own = {name: seeds_of(m) for name, m in new.items()}
    nat, hard, dev = (new[name]['episodes'] for name in NEW)
    dev_nat, dev_hard = dev[:DEV['natural']], dev[DEV['natural']:]
    used = registered()
    assert len(nat) == NAT['count'] == len(own[NAT['name']]), 'natural training manifest size'
    assert [e['sc2_seed'] for e in nat] == list(range(NAT['seed'], NAT['seed'] + NAT['count'])), 'natural seeds must run 330000000..330009999'
    for c in range(NAT['count'] // NAT['block']):
        block = generate_manifest(CONFIG, NAT['block'], NAT['seed'] + NAT['block'] * c)['episodes']
        assert [e['sha256'] for e in nat[NAT['block'] * c:NAT['block'] * (c + 1)]] == [e['sha256'] for e in block], 'block %d is not replayable' % c
    assert len(hard) == HARD['count'] == len(own[HARD['name']]), 'hard training manifest size'
    assert all(is_hard(e) for e in hard), 'every hard-training opening has at least three Stalkers and a scattered spawn'
    assert HARD['seed'] <= min(own[HARD['name']]) and max(own[HARD['name']]) < HARD['seed'] + HARD['draw'], 'hard seeds inside the drawn range'
    assert len(dev) == DEV['natural'] + DEV['hard'] == len(own[DEV['name']]), 'dev tracking manifest size'
    assert all(is_hard(e) for e in dev_hard), 'indices 201..300 of the dev manifest must be hard-subgroup openings'
    replay = generate_manifest(CONFIG, DEV['natural'], DEV['seed'])['episodes']
    assert [e['sha256'] for e in dev_nat] == [e['sha256'] for e in replay], 'the natural part of the dev manifest must be replayable from 335000000'
    sets = historical()
    report = []
    for name in NEW:
        mine = own[name]
        for other in NEW:
            assert other == name or not (mine & own[other]), ('overlap between new manifests', name, other)
        hits = {label: len(mine & seeds) for label, seeds in sets.items()}
        legacy = sum(LEGACY_RL[0] <= s <= LEGACY_RL[1] for s in mine)
        assert not any(hits.values()), ('seed overlap with an earlier set', name, hits)
        assert not legacy, ('seed overlap with the legacy RL range', name, legacy)
        assert mine <= used, ('seeds missing from used_seeds.json', name, len(mine - used))
        report.append((name, len(mine), min(mine), max(mine), hits, legacy))
    drawn = {s for lo, hi in RESERVED for s in range(lo, hi + 1)}
    assert drawn <= used, 'every drawn seed of the filtered manifests must stay reserved in used_seeds.json'
    if verbose:
        print('isolation check passed for %d manifests. Earlier sets: %s; legacy RL range %d..%d' % (
            len(NEW), ', '.join('%s %d seeds' % (k, len(v)) for k, v in sets.items()), *LEGACY_RL))
        for name, count, lo, hi, hits, legacy in report:
            print('  %-16s %6d openings, sc2 seeds %d..%d; overlap with each earlier set %s; with the legacy RL range %d; all registered: yes'
                  % (name, count, lo, hi, hits, legacy))
    return report


def gen():
    assert not any(n.manifest(name).exists() for name in NEW), 'refusing to overwrite an existing PPO manifest'
    sets = historical()
    old = registered() | set().union(*sets.values())
    for lo, hi in PLANNED:
        assert not any(lo <= s <= hi for s in old), ('planned range overlaps a used seed', lo, hi)
        assert not (lo <= LEGACY_RL[1] and hi >= LEGACY_RL[0]), ('planned range overlaps the legacy RL range', lo, hi)
    bases = [NAT['seed'] + NAT['block'] * c for c in range(NAT['count'] // NAT['block'])]
    blocks = [(base, generate_manifest(CONFIG, NAT['block'], base)['episodes']) for base in bases]
    nat = combine(NAT['seed'], [e for _, episodes in blocks for e in episodes])
    matches = [e for e in generate_manifest(CONFIG, HARD['draw'], HARD['seed'])['episodes'] if is_hard(e)]
    assert len(matches) >= HARD['count'], ('not enough hard openings among the draws', len(matches))
    hard = combine(HARD['seed'], matches[:HARD['count']])
    dev_nat = generate_manifest(CONFIG, DEV['natural'], DEV['seed'])['episodes']
    dev_matches = [e for e in generate_manifest(CONFIG, DEV['hard_draw'], DEV['hard_seed'])['episodes'] if is_hard(e)]
    assert len(dev_matches) >= DEV['hard'], ('not enough hard openings for the dev manifest', len(dev_matches))
    dev = combine(DEV['seed'], dev_nat + dev_matches[:DEV['hard']])
    for name, m in zip(NEW, (nat, hard, dev)):
        n.write(n.manifest(name), m)
    layout = dict(manifest=NAT['name'], block=NAT['block'],
                  blocks=[dict(first_index=c * NAT['block'], last_index=(c + 1) * NAT['block'] - 1, opening_seed=base) for c, (base, _) in enumerate(blocks)])
    (HERE / 'manifests' / (NAT['name'] + '.layout.json')).write_text(json.dumps(layout, indent=1) + '\n')
    used = registered() | seeds_of(nat) | seeds_of(dev) | {s for lo, hi in RESERVED for s in range(lo, hi + 1)}
    (HERE / 'used_seeds.json').write_text(json.dumps(sorted(used)))
    print('written %s (%d openings in %d replayable blocks); %s (%d kept of %d matches among %d draws); %s (%d = %d natural + %d hard of %d matches among %d draws)'
          % (NAT['name'], len(nat['episodes']), len(blocks), HARD['name'], len(hard['episodes']), len(matches), HARD['draw'],
             DEV['name'], len(dev['episodes']), len(dev_nat), DEV['hard'], len(dev_matches), DEV['hard_draw']))
    check()


def baseline():
    wins = dict(all=[0, 0], natural=[0, 0], hard=[0, 0])
    games = []
    for i in range(1, DEV['natural'] + DEV['hard'] + 1):
        home = run.n.home(DEV['name'], 'k_kiteafter', i)
        done = home / 'complete.json'
        assert done.is_file(), ('game not played yet', i)
        result = json.loads((home / str(json.loads(done.read_text())['attempt']) / 'result.json').read_text())['episode']
        games.append(dict(index=i, sc2_seed=result['sc2_seed'], outcome=result['outcome'], steps=result['steps']))
        for key in ('all', 'natural' if i <= DEV['natural'] else 'hard'):
            wins[key][0] += result['outcome'] == 'win'
            wins[key][1] += 1
    arm = n.read(n.arm_path('k_kiteafter'))
    report = dict(split=DEV['name'], arm='k_kiteafter', arm_sha256=n.sha(n.arm_path('k_kiteafter')), frozen_g_variant=arm['variant'],
                  manifest_sha256=n.sha(n.manifest(DEV['name'])), purpose='development tracking only, never acceptance',
                  natural_games=DEV['natural'], hard_games=DEV['hard'], games=games,
                  win_rate={k: v[0] / v[1] for k, v in wins.items()}, wins={k: v[0] for k, v in wins.items()})
    (HERE / 'ppo_dev_eval_baseline.json').write_text(json.dumps(report, indent=1) + '\n')
    print('frozen G on %s: all %d/%d = %.2f%%; natural %d/%d = %.2f%%; hard %d/%d = %.2f%%' % (
        DEV['name'], wins['all'][0], wins['all'][1], 100 * wins['all'][0] / wins['all'][1], wins['natural'][0], wins['natural'][1],
        100 * wins['natural'][0] / wins['natural'][1], wins['hard'][0], wins['hard'][1], 100 * wins['hard'][0] / wins['hard'][1]))
    return report


if __name__ == '__main__':
    {'gen': gen, 'check': check, 'baseline': baseline}[sys.argv[1]]()
