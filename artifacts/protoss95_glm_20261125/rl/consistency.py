"""Consistency report for the corrected implementation. Runs in .venv-coevolution.

1. critic: training path and rollout path agree beat by beat, with dead units, variable lengths and padding;
           editing a future beat never changes an earlier value; editing a dead unit never changes a value.
2. features: the two exposure directions are distinct fields; a mixed roster with nobody losing health gives a
           zero enemy-health change; history frames are in true time order and the shuffled variant carries the same
           information.
3. shaping: for a full game split into segments, potential-based shaping telescopes to minus the initial potential.
"""
import sys
from pathlib import Path

import numpy as np
import torch

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import rlnet2
import rlfeat2
import train2

ok = True


def check(name, passed, detail=''):
    global ok
    ok &= bool(passed)
    print('%-4s %s %s' % ('PASS' if passed else 'FAIL', name, detail))


def critic(variant):
    w = rlnet2.initial(variant, 1)
    net = train2.Net(w)
    rng = np.random.default_rng(5)
    dim = rlfeat2.DIMS[variant]
    x = rng.normal(size=(2, 6, 5, dim)).astype(np.float32)
    alive = np.ones((2, 6, 5), bool)
    alive[1, 3:, 2] = False            # unit 2 of episode 2 dies after beat 3
    alive[0, 4:, :] = False            # episode 1 is padded after beat 4
    with torch.no_grad():
        h2, _ = net(torch.from_numpy(x).reshape(-1, dim))
        training = net.value(h2.reshape(2, 6, 5, -1), torch.from_numpy(alive)).numpy()
    rollout = np.array([[rlnet2.value_of(w, rlnet2.forward(w, x[b, t])[1], alive[b, t]) for t in range(6)] for b in range(2)])
    check('critic output is [batch, beat]', training.shape == (2, 6), str(training.shape))
    use = alive.any(2)
    check('critic equals the rollout path on every beat with living units', np.abs(training - rollout)[use].max() < 2e-5,
          'max difference %.2e' % np.abs(training - rollout)[use].max())
    before = training.copy()
    x2 = x.copy()
    x2[0, 5, 0, :] += 1.                     # a future beat of episode 1
    x2[1, 4, 1, :] += 1.
    with torch.no_grad():
        after = net.value(net(torch.from_numpy(x2).reshape(-1, dim))[0].reshape(2, 6, 5, -1), torch.from_numpy(alive)).numpy()
    check('editing a future beat leaves earlier values unchanged', np.abs(after - before)[:, :4].max() < 1e-6,
          'max change %.2e' % np.abs(after - before)[:, :4].max())
    x3 = x.copy()
    x3[1, 4:, 2, :] += 5.                    # a dead unit
    with torch.no_grad():
        after = net.value(net(torch.from_numpy(x3).reshape(-1, dim))[0].reshape(2, 6, 5, -1), torch.from_numpy(alive)).numpy()
    check('editing a dead unit changes nothing', np.abs(after - before).max() < 1e-6)
    # a trace-driven check: the same observation through the trace form and through the feature stack is finite
    sys.path.insert(0, str(HERE.parent / 'trials'))
    import lib
    g = lib.game('dev1', 's2_len64', 1)
    tracker = rlfeat2.Tracker()
    worst = 0.
    for r in g['rows']:
        obs = rlfeat2.from_trace(r)
        feat, al, compact = rlfeat2.features(obs, r['actions'], tracker, variant)
        tracker.update(obs, compact)
        worst = max(worst, float(np.abs(feat).max()))
    check('features on a real game are finite', np.isfinite(worst))


def features():
    sys.path.insert(0, str(HERE.parent / 'trials'))
    import lib
    import math
    diff = n = 0
    for g in lib.panel('dev1', 's2_len64'):
        for r in g['rows']:
            obs = rlfeat2.from_trace(r)
            for a, u in obs['allies'].items():
                if not u['alive'] or not obs['foes']:
                    continue
                me = any(rlfeat2.strikes(v['t'], u['t'], math.dist(u['pos'], v['pos'])) for v in obs['foes'].values())
                them = any(rlfeat2.strikes(u['t'], v['t'], math.dist(u['pos'], v['pos'])) for v in obs['foes'].values())
                n += 1
                diff += me != them
    check('exposure has two distinct directions on real games', diff > 0, '%d of %d living unit-beats differ (dev1)' % (diff, n))
    # mixed roster, nobody loses health: the enemy-health change must be zero
    foe = {'e0': dict(t=73, pos=[20., 16.], hp=100., sh=50.), 'e2': dict(t=4, pos=[22., 10.], hp=200., sh=150.)}
    allies = {'u%d' % i: dict(t=[73, 74, 4, 73, 74][i], pos=[5. + i, 16.], hp=100., sh=50., cd=0., alive=True) for i in range(5)}
    legal = {'u%d' % i: np.array([0, 1, 1, 1, 1, 1, 0, 0, 0, 0, 0], bool) for i in range(5)}
    tracker = rlfeat2.Tracker()
    for beat in (6, 7, 8, 9):                  # four distinguishable beats: the baseline orders differ every beat
        obs = dict(allies=allies, foes=foe, legal=legal, beat=beat)
        x, al, compact = rlfeat2.features(obs, [1 + (beat + i) % 4 for i in range(5)], tracker, 'hist')
        tracker.update(obs, compact)
    own = rlfeat2.F_OWN
    check('enemy-health change is zero when nobody loses health (mixed roster)', abs(x[0, own + 6]) < 1e-6 and abs(compact[0, 7]) < 1e-6)
    obs = dict(allies=allies, foes=foe, legal=legal, beat=10)
    xh, _, _ = rlfeat2.features(obs, [1] * 5, tracker, 'hist')
    xr, _, _ = rlfeat2.features(obs, [1] * 5, tracker, 'histshuf')
    cur = rlfeat2.DIM_CUR
    check('true-order and shuffled history carry the same information', np.allclose(np.sort(xh[0, cur:].reshape(-1)), np.sort(xr[0, cur:].reshape(-1))))
    check('true order puts the most recent beat last', np.allclose(xh[0, -rlfeat2.F_HIST:], tracker.window[-1][0]))
    check('the four history frames are distinguishable', len({tuple(np.round(f[0], 6)) for f in tracker.window}) == 4)
    seats = set()
    for beat in range(10, 70):
        o = dict(allies=allies, foes=foe, legal=legal, beat=beat)
        xs, _, _ = rlfeat2.features(o, [1] * 5, tracker, 'histshuf')
        seats.add(next(i for i in range(rlfeat2.K_HIST) if np.allclose(xs[0, cur + i * rlfeat2.F_HIST:cur + (i + 1) * rlfeat2.F_HIST], tracker.window[-1][0])))
    check('shuffled order moves the most recent beat around', len(seats) == rlfeat2.K_HIST, 'most recent frame seen at positions %s' % sorted(seats))


def shaping():
    rng = np.random.default_rng(3)
    gamma, T = 0.97, 40
    phi = rng.normal(size=T + 1)
    phi[-1] = 0.                                 # terminal potential is zero
    true_reward = np.zeros(T)
    true_reward[-1] = 1.
    total = 0.
    start = 0
    while start < T:
        k = int(rng.integers(1, 7))
        end = min(T, start + k)
        shaped = gamma ** (end - start) * phi[end] - phi[start]
        total += gamma ** start * (shaped + sum(gamma ** i * true_reward[start + i] for i in range(end - start)))
        start = end
    unshaped = sum(gamma ** t * true_reward[t] for t in range(T))
    check('potential shaping telescopes on a full game', abs(total - (unshaped - phi[0])) < 1e-9,
          'shaped %.6f, unshaped %.6f, difference %.6f' % (total, unshaped, total - unshaped))


if __name__ == '__main__':
    for variant in ('memless', 'hist'):
        print('critic and feature checks for', variant)
        critic(variant)
    features()
    shaping()
    print('ALL PASS' if ok else 'SOME CHECKS FAILED')
    sys.exit(0 if ok else 1)
