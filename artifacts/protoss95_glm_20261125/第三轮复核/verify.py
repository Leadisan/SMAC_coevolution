"""Read existing gC traces and compare the saved critic's training and sampling paths."""
import collections
import gzip
import json
from pathlib import Path
import sys

HERE = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(HERE / 'rl'))
import numpy as np
import torch
import rlnet
import train


def critic_check():
    with np.load(HERE / 'rl/weights/snap_150.npz') as f:
        weights = dict(f)
    rng = np.random.default_rng(13)
    x = rng.normal(size=(2, 6, 5, rlnet.DIM)).astype(np.float32)
    net = train.Net(weights)
    alive = torch.ones(2, 6, 5)
    def training_value(inputs):
        with torch.no_grad():
            h, _ = net(torch.from_numpy(inputs))
            return net.value(h, alive).numpy()
    before = training_value(x)
    worker = np.array([[rlnet.value_of(weights, beat, np.ones(5)) for beat in episode] for episode in x])
    # Perturb only the future of the first episode.
    x[0, -1, 0, :] += 1.
    print('critic shapes (training, rollout):', before.shape, worker.shape)
    print('change to first episode training value after editing last beat:', float((training_value(x)-before)[0, 0]))


def game(split, arm, number):
    p = HERE / 'trials/games' / split / arm / f'{number:03d}'
    attempt = json.loads((p/'complete.json').read_text())['attempt']
    p = p / str(attempt)
    with gzip.open(p/'trace.jsonl.gz', 'rt') as f:
        rows = list(map(json.loads, f))
    return rows, json.loads((p/'result.json').read_text())['episode']


def fired(rows, actor, start, length):
    for i in range(start, min(start + length, len(rows)-1)):
        a = rows[i]['allies'].get(actor)
        b = rows[i+1]['allies'].get(actor)
        if a and b and b[4] > max(0., a[4]-8.) + .3:
            return True
    return False


def contract_check():
    cases = json.loads((HERE/'trials/scripts/gC_opps.json').read_text())
    stats = collections.defaultdict(collections.Counter)
    for k, case in enumerate(cases, 1):
        base = game(case['split'], 's2_len64', case['index'])
        other = game('gC', 'sc_gC_both', k)
        assert base[1]['initial_state_sha256'] == other[1]['initial_state_sha256']
        i = case['beat']-1
        actors = (case['A'], case['B'])
        row = base[0][i]
        assert row['step'] == case['beat']
        strict = all(not any(row['masks'][int(a[1:])][6:11]) for a in actors)
        for group in (['all', 'strict_subset'] if strict else ['all']):
            for label, (rows, ep) in [('base', base), ('both', other)]:
                acc = stats[group, label]
                acc['games'] += 1
                acc['wins'] += ep['outcome'] == 'win'
                for name, start in [('from_command', i), ('from_next_beat', i+1)]:
                    acc[name] += all(fired(rows, a, start, 2) for a in actors)
    for key, counts in stats.items():
        print(*key, dict(counts))


if __name__ == '__main__':
    critic_check()
    contract_check()
