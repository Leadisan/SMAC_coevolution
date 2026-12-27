"""Offline checks. No port, model service or SC2 is used."""
import unittest
from types import SimpleNamespace
import numpy as np
import torch

from paper_coev.coev_v52.run_v52_coev_main import V52CoordinatorRunner, V52AlignedCombatEnv
from paper_coev.protocol import assert_paired
from paper_coev.vec_env import get_obs_layout
from .common import load, plan, CPU, fresh_panel, Exclusions
from .finish import Runner
from .repair import SupportedRegroup
from .stats import compare, holm
from .study import CELLS, DOMAINS, GuidedCombat, ROUNDS, controller, matches


def stub():
    return SimpleNamespace(n_envs=16, n_agents=5, n_actions=11, race="protoss", state_shape=0,
                           obs_shape=0, episode_limit=120, set_regime=lambda *a:None)


class TestControls(unittest.TestCase):
    def test_capped_requests(self):
        env = SupportedRegroup(stub(),1.5,1.)
        env.set_regime("pure_reflect",14000211*31+17)
        for i in range(16):
            for _ in range(128):
                xy = np.array(env._spread_spec(i)["ally_start_positions"])
                d = np.linalg.norm(xy-xy.mean(axis=0),axis=-1).max()
                self.assertTrue(4.5 <= d <= 14)
        self.assertEqual(env.counts["accepted"],2048)
        self.assertGreater(env.counts["above"],0)

    def test_requested_domains_and_unmodified_workers(self):
        for target in DOMAINS:
            env = GuidedCombat(stub(),{},CPU,dict(domain=target,focused_workers=8))
            ref = V52AlignedCombatEnv(stub(),plan("none"),{},None,CPU)
            for obj in (env,ref):
                obj.set_regime("in_dist",14003231*31+17)
            for i in range(16):
                for _ in range(5):
                    sp = env._next_spec(i)
                    if i < 8:
                        self.assertTrue(matches(sp,target))
                    else:
                        self.assertEqual(sp,ref._next_spec(i))
        self.assertEqual(sum(n for n,_ in ROUNDS.values())+122312,398792)

    def test_mixed_route_with_restarts(self):
        torch.set_num_threads(1)
        m = {k:load(controller("fixed",i)) for i,k in enumerate(["old","new"],1)}
        route = {k:("old" if k.startswith("compact") else "new") for k in CELLS}
        r = Runner(route,m,3)
        obs = np.zeros((2,5,m["old"].obs_dim),dtype=np.float32)
        own = get_obs_layout("protoss",5)["own_start"]
        obs[:,:,own:own+2] = 1
        obs[0,:,own+2] = [0,.1,.3,.4,.7]
        obs[0,:,own+5] = 1
        obs[1,:,own+4] = 1
        avail = np.ones((2,5,11),dtype=np.float32)
        avail[:,:,0] = 0
        r.reset_envs([2,0],obs,avail)
        self.assertEqual(r.which,{2:"new",0:"old"})
        self.assertEqual(r.opening,{2:"spread_melee",0:"compact_balanced"})
        actions = r.act(obs,avail,[2,0])
        for i,k in enumerate(["new","old"]):
            ref = V52CoordinatorRunner(plan("none"),{},m[k],1,CPU)
            ref.reset_envs([0],obs[i:i+1],avail[i:i+1])
            np.testing.assert_array_equal(actions[i],ref.act(obs[i:i+1],avail[i:i+1],[0])[0])
        r.on_terminal(2,obs[0],avail[0])
        self.assertEqual(r.get_env_telemetry(2)["selected_sha256"],"new")
        r.reset_envs([2],obs[1:],avail[1:])
        self.assertEqual(r.which[2],"old")
        np.testing.assert_array_equal(r.act(obs[1:],avail[1:],[2])[0],actions[1])

    def test_pairing_and_families(self):
        z = compare([1]*70+[0]*34+[1]*196,[0]*70+[1]*34+[1]*196)
        self.assertEqual(z["pp"],12)
        self.assertAlmostEqual(z["p"],.0005342,places=6)
        self.assertEqual(holm(dict(a=.02,b=.03,c=.7)),dict(a=.06,b=.06,c=.7))
        eps = dict(episodes=[dict(case_id="a",seed=1,initial_state_hash="0"*64,strict_restart=True)])
        with self.assertRaises(ValueError):
            assert_paired(eps,dict(episodes=[dict(eps["episodes"][0],seed=2)]))

    def test_panel_disjoint(self):
        ex = Exclusions()
        a = fresh_panel(ex,"a",6000000,100)
        b = fresh_panel(ex,"b",6000000,100)
        self.assertFalse({c["seed"] for c in a["cases"]} & {c["seed"] for c in b["cases"]})


if __name__=="__main__":
    unittest.main()
