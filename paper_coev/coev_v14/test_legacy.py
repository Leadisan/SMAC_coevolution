"""Synthetic public observations, native frozen V11 weights and both executors on CPU."""
import unittest

import numpy as np
import torch

from paper_coev.coev_v11 import arena as original, contracts as native
from paper_coev.coev_v13 import contracts as prior
from . import arena, contracts, legacy
from .common import STARTS, read


def scenarios(t):
    """Synthetic wide and tight rosters, partial release, contact, loss and expiry."""
    obs = np.zeros((6, 5, 92), np.float32)
    avail = np.zeros((6, 5, 11), np.float32)
    avail[:, :, 1:6] = 1.
    obs[:, :, :4] = 1.
    obs[:, :, -7:-5] = 1. - t / 50.
    wide = np.array([[2, 8], [4, 6], [3, 3], [2, 4], [12, 7]], float)
    tight = np.array([[3, 7], [4, 5], [3, 6], [4, 7], [4, 4]], float)
    obs[:, :, -5:-3] = wide / 32.
    obs[3:, :, -5:-3] = tight / 32.
    if t >= 5:
        obs[0, :, -5:-3] = tight / 32.
        obs[1, :, -5:-3] = (32 - tight) / 32.
    else:
        obs[1, :, -5:-3] = (32 - wide) / 32.
    for i, team in enumerate(([0,0,1,1,2], [0,0,1,1,1], [0,0,0,1,1]) * 2):
        obs[i, np.arange(5), np.asarray(team) - 3] = 1
    if t >= 2:
        obs[:, :, 4:13] = [1, .183, .18, 0, .5, 1, 1, 0, 0]
        obs[:, :, 13:22] = [1, .284, .28, 0, .3, .1, 0, 0, 1]
        avail[:, 0, 6:8] = 1.
        if t >= 6:
            avail[0, 1:, 6:] = avail[0, 0, 6:]
    if t >= 8:
        obs[0, -2:] = 0.
        avail[0, -2:] = 0.
        avail[0, -2:, 0] = 1.
    return obs, avail


def frame(t, i):
    o, av = scenarios(t)
    return arena.augment(arena.extract_live_team_state_v9(
        o[i], av[i], step_idx=t, first_contact_step=None, opening_cell=''), av[i])


class OpeningTests(unittest.TestCase):
    def test_policy_and_routes(self):
        for seed in STARTS:
            base = read(legacy.inputs(seed)[0])['training']['base']
            self.assertTrue(base['ckpt'].endswith(
                f's{seed-4000}/stage1_kbase/s1b_coop/model_final.pt'))
            engines = []
            for mod, fn in [(original, legacy.reference), (arena, legacy.initial)]:
                lib, plan = fn(seed)
                b, actors = mod.load_actors(base, lib, 'cpu')
                self.assertTrue(all(not p.requires_grad for m in actors.values() for p in m.parameters()))
                engine = mod.Engine(plan, lib, b, actors, 6, 'cpu')
                engine.reset_envs(range(6), *scenarios(0))
                engines.append(engine)
            a, b = engines
            assignments = 0
            for t in range(28):
                o, av = scenarios(t)
                old, new = [engine.act(o, av, range(6)) for engine in engines]
                np.testing.assert_array_equal(old, new)
                self.assertTrue(torch.equal(a.h, b.h))
                for i in range(6):
                    state, groups, _ = a.previous[i]
                    state2, groups2, _ = b.previous[i]
                    self.assertEqual('M' in groups, '1' in groups2)
                    if 'M' in groups:
                        assignments += 1
                        members = groups['M']
                        np.testing.assert_array_equal(members, groups2['1'])
                        x = native.features(state, groups, a.route[i].tasks)
                        y = contracts.features(state2, groups2, b.route[i].tasks)
                        np.testing.assert_array_equal(x[members], y[members, :, :32])
                        z = prior.features(state2, groups2, b.route[i].tasks)
                        np.testing.assert_array_equal(z, y[:, :, :40])
                        self.assertEqual(b.info[i].frames[-1]['route_inputs']['xy'], state['xy'].tolist())
            self.assertGreater(assignments, 0)
            self.assertTrue(all(not c[1] for c in b.previous.values()))

    def test_reassign_priority_and_timing(self):
        lib, plan = legacy.initial(7200)
        lib['2'] = dict(task={})
        new = dict(plan[0], skill='2', limit=1, duration=1)
        route = contracts.Route([new, *plan], lib, frame(0, 0))
        groups = route.assign(frame(0, 0))
        self.assertEqual(groups['2'].sum(), 1)
        self.assertEqual(groups['1'].sum(), 4)
        self.assertFalse((groups['1'] & groups['2']).any())
        self.assertEqual(route.assign(frame(1, 0))['1'].sum(), 4)
        # Skill 2 can use the public eligibility signal even after retirement of skill 1.
        route = contracts.Route([new], lib, frame(0, 0))
        self.assertEqual(list(route.assign(frame(0, 0))), ['2'])
        # The frozen policy can also be redeployed on previously excluded tight starts.
        modified = [dict(plan[0], when=[], anchor='median', target='weak', duration=1)]
        route = contracts.Route(modified, lib, frame(0, 3))
        self.assertEqual(route.assign(frame(0, 3))['1'].sum(), 5)
        self.assertFalse(route.assign(frame(1, 3)))


if __name__ == '__main__':
    unittest.main()
