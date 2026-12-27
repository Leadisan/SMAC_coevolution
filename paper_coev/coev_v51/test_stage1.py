"""Pure-CPU unit tests for BiCoSkill V5.1 Stage 1 compatibility runner, bootstrap, and frozen inputs."""

from __future__ import annotations

import unittest

import numpy as np
import torch

from paper_coev.coev_v41.networks_v41 import EntityTransformerV41ActorCritic
from paper_coev.coev_v51.stage1_compatibility import (
    V51CompatRunner,
    bootstrap_interaction_ci,
    verify_frozen_inputs,
)


class TestStage1Compatibility(unittest.TestCase):
    def test_frozen_inputs_and_p3_checkpoints_present(self):
        meta = verify_frozen_inputs()
        self.assertEqual(len(meta["frozen"]), 3)
        self.assertEqual(len(meta["weights"]), 7)
        for name, info in meta["weights"].items():
            self.assertEqual(len(info["sha256"]), 64, name)

    def test_bootstrap_interaction_exact(self):
        # 10 episodes: w00=0, w01=0, w10=0, w11=1 -> interaction = +100pp, CI=[100, 100]
        res = bootstrap_interaction_ci([0] * 10, [0] * 10, [0] * 10, [1] * 10, n_resamples=2000, seed=42)
        self.assertEqual(res["net"], 10)
        self.assertAlmostEqual(res["delta_pp"], 100.0, places=2)
        self.assertEqual(res["percentile95_pp"], [100.0, 100.0])

    def test_runner_telemetry_and_goal_modes(self):
        n_act, n_a = 11, 5
        from paper_coev.coev_v41.networks_v41 import load_v41_model
        from paper_coev.coev_v51.stage1_compatibility import FROZEN_V5_P3_WEIGHTS

        m_cb, _ = load_v41_model(FROZEN_V5_P3_WEIGHTS["F11_R2_general"], torch.device("cpu"))
        m_rg, _ = load_v41_model(FROZEN_V5_P3_WEIGHTS["F11_R2_regroup"], torch.device("cpu"))
        real_obs_dim = int(m_cb.obs_dim)
        obs = np.zeros((1, n_a, real_obs_dim), dtype=np.float32)
        avail = np.ones((1, n_a, n_act), dtype=np.float32)
        # Set alive HP & shield in own-feature tail (own_hp=1.0, own_sh=1.0)
        obs[0, :, -5] = 1.0
        obs[0, :, -4] = 1.0
        # Put ally relative coords in ally block so extract_ally_xy_vit sees alive units
        for mode in ("clipped_west", "team_centroid"):
            runner = V51CompatRunner(
                cell_name=f"test_{mode}",
                regroup_model=m_rg,
                combat_model=m_cb,
                specialist_model=None,
                weight_digests={"regroup": "aaa", "combat": "bbb", "specialist": None},
                regroup_on_spread=True,
                regroup_min_dist=0.0,
                regroup_max_dist=99.0,
                goal_mode=mode,
                n_envs=1,
                device=torch.device("cpu"),
            )
            runner.reset_envs([0], obs, avail)
            acts = runner.act(obs, avail, [0], deterministic=True)
            self.assertEqual(acts.shape, (1, n_a))
            runner.on_terminal(0, obs[0], avail[0])
            tel = runner.get_env_telemetry(0)
            self.assertEqual(tel["goal_mode"], mode)
            self.assertEqual(tel["step_count"], 1)
            self.assertEqual(len(tel["actions_sha256"]), 64)
            self.assertIn("real_init_dist_clipped_west", tel)
            self.assertIn("real_init_dist_centroid", tel)


if __name__ == "__main__":
    unittest.main()
