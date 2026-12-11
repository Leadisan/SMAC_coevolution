"""Reader for the pure demonstration set of the frozen deployment G (data_g_demo/).

    import load
    for g in load.games('nat'):          # or 'hard'; or a set of seeds: load.games('nat', seeds={320000007})
        g['exec']                        # int8 [T,5]  commands G gave (= g['base'] in this set)
        g['legal']                       # uint8 [T,5,11]
        g['ally'], g['enemy']            # float32 [T,5,9], [T,5,7]
        ...

Per-game fields are scalars or small arrays; per-beat fields are arrays whose first axis is the beat.
See README.md next to this file for every field. Nothing here depends on any other deployment.
"""
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
BEATS = ('ally', 'enemy', 'legal', 'dist', 'reach', 'limit', 'flags', 'move', 'base', 'exec', 'beat', 'phase')
TYPES = {73: 'zealot', 74: 'stalker', 4: 'colossus'}


def games(subset, seeds=None):
    """Yield every collected game of a subset in manifest order (optionally only the given seeds)."""
    for path in sorted((HERE / subset).glob('part_*.npz')):
        with np.load(path) as z:
            data = {key: z[key] for key in z.files}
        ends = np.concatenate([[0], np.cumsum(data['len'])]).astype(int)
        for k in range(len(data['len'])):
            if seeds is not None and int(data['seed'][k]) not in seeds:
                continue
            game = {key: (v[ends[k]:ends[k + 1]] if key in BEATS else v[k]) for key, v in data.items()}
            game.update(subset=subset, shard=path.name)
            yield game


def summary(subset):
    """Win rate, mean beats and game count without loading the per-beat arrays."""
    wins = count = beats = 0
    outcomes = {}
    for path in sorted((HERE / subset).glob('part_*.npz')):
        with np.load(path) as z:
            for o in z['outcome']:
                outcomes[str(o)] = outcomes.get(str(o), 0) + 1
            wins += int((z['outcome'] == 'win').sum())
            count += len(z['outcome'])
            beats += int(z['len'].sum())
    return dict(subset=subset, games=count, wins=wins, win_rate=wins / max(1, count), mean_beats=beats / max(1, count), outcomes=outcomes)
