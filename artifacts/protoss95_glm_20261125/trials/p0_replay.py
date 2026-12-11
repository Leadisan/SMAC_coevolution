"""Same-prefix replays: one G game per trigger of the K0 games, identical to the K0 game before the trigger's beat.

  p0_replay.py make <k0 arm> <first> <last>     write trials/scripts/p0replay_<n>.json (n = ordinal of the trigger in its game)
  p0_replay.py play <k0 arm> <workers>          register arms p0replay_<n> and play only the games that have an n-th trigger

In the replay G decides alone from the trigger's beat on, so what the supporter 乙 does there is what G would have done
from the same state. These games are analysis material, not a deployment.
"""
import json
import sys
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

import branchrun
import p0_k0_report as R
import run

HERE = Path(__file__).resolve().parent
n = run.n
MODULE = 'artifacts/protoss95_glm_20261125/skills/prefix_replay.py'


def make(arm, first, last):
    tables = {}
    games = 0
    for g in R.load('sh1', arm, first, last):
        games += 1
        ordinal = 0
        for tr in R.triggers(g):
            ordinal += 1
            tables.setdefault(ordinal, {})['%s/%03d' % (g['split'], g['index'])] = tr['t0']
    (HERE / 'scripts').mkdir(exist_ok=True)
    for old in HERE.glob('scripts/p0replay_*.json'):
        old.unlink()
    for ordinal, table in tables.items():
        (HERE / 'scripts' / ('p0replay_%d.json' % ordinal)).write_text(json.dumps(table, sort_keys=True))
    print('make: %d games, %d triggers; ordinals %s' % (games, sum(len(t) for t in tables.values()), sorted(tables)))


def register(name, source):
    base = n.read(n.arm_path('k_kiteafter'))
    sources = dict(base['sources'])
    sources.update(n.frozen((HERE.parent / 'skills' / 'prefix_replay.py').resolve()))
    path = n.arm_path(name)
    if path.exists():
        path.unlink()
    n.write(path, dict(module=MODULE, variant='%s~%s' % (name, source), sources=sources))
    n.verify(sources)


def play(source, workers):
    n.one = branchrun.one
    for path in sorted(HERE.glob('scripts/p0replay_*.json'), key=lambda p: int(p.stem.split('_')[1])):
        name = path.stem
        register(name, source)
        table = json.loads(path.read_text())
        jobs = [(key.split('/')[0], name, int(key.split('/')[1])) for key in table]
        pending = [j for j in jobs if not (n.home(*j) / 'complete.json').is_file()]
        groups = [pending[i:i + 5] for i in range(0, len(pending), 5)]
        with ProcessPoolExecutor(min(workers, len(groups))) as pool:
            for f in as_completed([pool.submit(run.batch, chunk) for chunk in groups]):
                f.result()
        left = sum(1 for j in jobs if not (n.home(*j) / 'complete.json').is_file())
        print('replay %s: %d games, incomplete %d' % (name, len(jobs), left), flush=True)


if __name__ == '__main__':
    if sys.argv[1] == 'make':
        make(sys.argv[2], int(sys.argv[3]), int(sys.argv[4]))
    if sys.argv[1] == 'play':
        play(sys.argv[2], int(sys.argv[3]))
