"""Pure-CPU unit tests for V5.1 Stage 2: GPT's exact enemy-unseen counterexample + multi-role support masking."""

from __future__ import annotations

import unittest

import numpy as np
import torch

from paper_coev.coev_v41.networks_v41 import load_v41_model
from paper_coev.coev_v51.stage2_multirole import (
    DEFAULT_WEIGHTS,
    MultiRoleDivisionRunner,
    StrictPeelSupportTaskV51,
    select_supporters,
    statistical_shrinkage_selector,
)
from paper_coev.networks import get_obs_layout


class TestStage2MultiRole(unittest.TestCase):
    def test_gpt_synthetic_enemy_unseen_counterexample_rejected(self):
        """Reproduces GPT's exact audit.py visibility_test(): disappearing enemy MUST yield 0.0 damage!"""
        layout = get_obs_layout("protoss")
        own, enemy, width = layout["own_start"], layout["enemy_start"], layout["enemy_feat"]
        obs = np.zeros((5, layout["total"]), np.float32)
        obs[:, own : own + 2] = 1.0
        obs[0, own : own + 2] = 0.4
        obs[:, own + 4] = 1.0  # stalker type
        # Two enemies visible at full HP+shield (1.0 + 1.0 = 2.0 each)
        for offset in (enemy, enemy + width):
            obs[:, offset + 4 : offset + 7] = 1.0
        obs[:, enemy + 1] = 0.48
        obs[0, enemy + 1] = 0.32
        obs[:, enemy + width + 1] = 0.42
        obs[0, enemy + width + 1] = 0.71
        obs[1:, enemy + width] = 1.0

        for lost in (False, True):
            task = StrictPeelSupportTaskV51(obs, peel_id=0, support_count="all", race="protoss")
            after = obs.copy()
            after[0, enemy + 1] = 0.71
            if lost:
                # Enemy 0 leaves sight range without losing any tracked HP!
                after[:, enemy : enemy + width] = 0.0
            for _ in range(3):
                _, done, info = task.advance(after, np.array([2, 7, 7, 7, 7]))
                if done:
                    break
            # In BOTH cases, zero tracked enemy damage MUST be reported!
            self.assertAlmostEqual(info["cum_tracked_enemy_dmg"], 0.0, places=6)
            if lost:
                self.assertEqual(info["unknown_disappear_events"], 1)
            else:
                self.assertEqual(info["unknown_disappear_events"], 0)

    def test_support_count_0_1_all_and_runner(self):
        m_succ, _ = load_v41_model(DEFAULT_WEIGHTS["successor_f10_r3"], torch.device("cpu"))
        m_peel, _ = load_v41_model(DEFAULT_WEIGHTS["peel_A_new"], torch.device("cpu"))
        layout = get_obs_layout("protoss")
        own, enemy = layout["own_start"], layout["enemy_start"]
        obs = np.zeros((1, 5, layout["total"]), np.float32)
        avail = np.ones((1, 5, 11), np.float32)
        obs[0, :, own : own + 2] = 1.0
        obs[0, 0, own : own + 2] = 0.4  # low HP ranged unit 0
        obs[0, :, own + 4] = 1.0  # stalker
        obs[0, :, enemy + 1] = 0.40  # enemy close to unit 0
        obs[0, :, enemy + 4] = 1.0  # enemy alive

        self.assertEqual(len(select_supporters(obs[0], 0, "0")), 0)
        self.assertEqual(len(select_supporters(obs[0], 0, "1")), 1)
        self.assertEqual(len(select_supporters(obs[0], 0, "all")), 4)

        for mode, exp_sup in [("none", 0), ("peel_b0", 0), ("peel_b1", 1), ("peel_ball", 4)]:
            plan = {"melee_heavy": mode, "balanced": mode, "ranged_only": mode}
            runner = MultiRoleDivisionRunner(
                cell_name=f"test_{mode}",
                successor_model=m_succ,
                peel_model=m_peel,
                supporter_model=m_peel,
                regime_plan=plan,
                n_envs=1,
                device=torch.device("cpu"),
            )
            runner.reset_envs([0], obs, avail)
            acts = runner.act(obs, avail, [0])
            self.assertEqual(acts.shape, (1, 5))
            runner.on_terminal(0, obs[0], avail[0])
            tel = runner.get_env_telemetry(0)
            self.assertTrue(tel["triggered"])
            self.assertEqual(tel["supporter_person_steps_total"], exp_sup)

    def test_shrinkage_selector(self):
        fake_card = {
            "overall": {
                "none": {"win_rate": 0.70, "avg_supporter_person_steps": 0.0},
                "peel_b0": {"win_rate": 0.75, "avg_supporter_person_steps": 0.0},
                "peel_b1": {"win_rate": 0.72, "avg_supporter_person_steps": 5.0},
                "peel_ball": {"win_rate": 0.65, "avg_supporter_person_steps": 20.0},
            },
            "by_roster": {
                "melee_heavy": {
                    "none": {"n": 40, "win_rate": 0.80, "avg_supporter_person_steps": 0.0},
                    "peel_b0": {"n": 40, "win_rate": 0.75, "avg_supporter_person_steps": 0.0},
                    "peel_b1": {"n": 40, "win_rate": 0.70, "avg_supporter_person_steps": 5.0},
                    "peel_ball": {"n": 40, "win_rate": 0.60, "avg_supporter_person_steps": 20.0},
                },
                "balanced": {
                    "none": {"n": 60, "win_rate": 0.65, "avg_supporter_person_steps": 0.0},
                    "peel_b0": {"n": 60, "win_rate": 0.78, "avg_supporter_person_steps": 0.0},
                    "peel_b1": {"n": 60, "win_rate": 0.72, "avg_supporter_person_steps": 5.0},
                    "peel_ball": {"n": 60, "win_rate": 0.60, "avg_supporter_person_steps": 20.0},
                },
                "ranged_only": {
                    "none": {"n": 4, "win_rate": 0.50, "avg_supporter_person_steps": 0.0},
                    "peel_b0": {"n": 4, "win_rate": 0.50, "avg_supporter_person_steps": 0.0},
                    "peel_b1": {"n": 4, "win_rate": 0.50, "avg_supporter_person_steps": 5.0},
                    "peel_ball": {"n": 4, "win_rate": 0.50, "avg_supporter_person_steps": 20.0},
                },
            },
        }
        p = statistical_shrinkage_selector(fake_card)
        self.assertEqual(p["melee_heavy"], "none")
        self.assertEqual(p["balanced"], "peel_b0")
        self.assertEqual(p["ranged_only"], "peel_b0")


if __name__ == "__main__":
    unittest.main()
