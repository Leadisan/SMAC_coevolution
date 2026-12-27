"""Pure-CPU unit tests for BiCoSkill V5 P2 & P3 (zero SC2, zero GPU, zero LLM calls)."""
from __future__ import annotations

import unittest
import numpy as np
import torch

from paper_coev.coev_v41.networks_v41 import EntityTransformerV41ActorCritic
from paper_coev.coev_v5_loop.p2_multirole import (
    ConcurrentRoleCoordinator,
    StrictPeelCoverTask,
    detect_peel_trigger,
    peel_contract_schema,
    peel_plan_schema,
)
from paper_coev.coev_v5_loop.p3_closed_loop import (
    P3CoordinatorRunner,
    contract_schema,
    joint_proposal_schema,
    plan_schema,
)
from paper_coev.coev_v5_loop.tactical_dsl import TacticalDSLRunner, dsl_schema
from paper_coev.vec_env import get_obs_layout
from jsonschema import Draft202012Validator


def _dummy_obs(n: int = 5, peel_low_hp: bool = False):
    lay = get_obs_layout("protoss", n)
    o = np.zeros((n, lay["total"]), dtype=np.float32)
    a = np.zeros((n, 6 + n), dtype=np.float32)
    a[:, 1:6] = 1.0
    a[:, 6] = 1.0  # enemy 0 shootable
    own_s = lay["own_start"]
    en_s, ef = lay["enemy_start"], lay["enemy_feat"]
    for i in range(n):
        o[i, own_s] = 0.45 if (peel_low_hp and i == 0) else 0.95  # hp
        o[i, own_s + 1] = 0.40 if (peel_low_hp and i == 0) else 0.95  # shield
        o[i, own_s + 2] = (10.0 + i) / 32.0
        o[i, own_s + 3] = 16.0 / 32.0
        o[i, own_s + 4] = 1.0  # stalker (ranged)
        # visible enemy 0 at distance 0.40
        o[i, en_s + 0] = 1.0
        o[i, en_s + 1] = 0.40
        o[i, en_s + 2] = 0.25
        o[i, en_s + 3] = 0.0
        o[i, en_s + 4] = 0.90
        o[i, en_s + 5] = 0.80
    return o, a


class TestP2P3(unittest.TestCase):
    def test_schemas_valid(self):
        for fn in (dsl_schema, peel_contract_schema, peel_plan_schema, plan_schema, contract_schema, joint_proposal_schema):
            Draft202012Validator.check_schema(fn())

    def test_tactical_dsl_5v5_and_6v6(self):
        prog = dict(
            rationale="test",
            target_priority="rare_first_then_lowest_hp",
            ranged_kite_hp_thresh=0.35,
            ranged_kite_dist_thresh=0.40,
            melee_focus_mode="closest_enemy",
            opening_regroup_spread=True,
            opening_regroup_max_steps=10,
            no_enemy_move_mode="team_centroid_then_center",
        )
        runner = TacticalDSLRunner(prog, "protoss", n_envs=2)
        for n in (5, 6):
            o, a = _dummy_obs(n)
            ob, ab = np.stack([o, o]), np.stack([a, a])
            runner.reset_envs([0, 1], ob, ab)
            acts = runner.act(ob, ab, [0, 1], deterministic=True)
            self.assertEqual(acts.shape, (2, n))
            for b in range(2):
                for i in range(n):
                    self.assertEqual(ab[b, i, acts[b, i]], 1.0)

    def test_strict_peel_cover_verifier_requires_cover_and_damage(self):
        contract = dict(
            hypothesis="test", w_sep=3.0, w_cover_fire=1.5, w_enemy_dmg=3.0,
            w_peel_loss=4.0, w_team_loss=2.0, w_time=0.02, w_success=3.0, w_fail=2.0,
            entropy_coef=0.01, trigger_hp_thresh=0.60, trigger_dist_thresh=0.55,
        )
        o0, a0 = _dummy_obs(5, peel_low_hp=True)
        pid = detect_peel_trigger(o0, 0.60, 0.55, "protoss")
        self.assertEqual(pid, 0)

        # Case A: PEEL reaches safe dist, but COVER does NOT attack -> MUST FAIL!
        t_fail = StrictPeelCoverTask(o0, contract, race="protoss", peel_id=pid)
        o_safe, _ = _dummy_obs(5, peel_low_hp=True)
        lay = get_obs_layout("protoss", 5)
        o_safe[0, lay["enemy_start"] + 1] = 0.80  # safe dist
        for _ in range(10):
            _, d, rec = t_fail.advance(o_safe, actions=np.array([5, 1, 1, 1, 1]))
            if d:
                break
        self.assertFalse(rec["skill_success"])
        self.assertEqual(rec["reason"], "weak_cover_fire")

        # Case B: PEEL reaches safe dist AND COVER attacks AND enemy HP drops -> MUST SUCCEED!
        t_ok = StrictPeelCoverTask(o0, contract, race="protoss", peel_id=pid)
        o_dmg = o_safe.copy()
        o_dmg[:, lay["enemy_start"] + 4] = 0.50  # enemy HP visibly dropped!
        for _ in range(10):
            _, d, rec = t_ok.advance(o_dmg, actions=np.array([5, 6, 6, 6, 6]))
            if d:
                break
        self.assertTrue(rec["skill_success"])
        self.assertEqual(rec["reason"], "success")

    def test_concurrent_role_coordinator_all_4_modes(self):
        lay = get_obs_layout("protoss", 5)
        m_rg = EntityTransformerV41ActorCritic(lay["total"] + 5, 139, 11, 5, "protoss", hidden_dim=64, entity_dim=32, goal_dim=5, state_goal_dim=3)
        m_cb = EntityTransformerV41ActorCritic(lay["total"], 136, 11, 5, "protoss", hidden_dim=64, entity_dim=32)
        m_pl = EntityTransformerV41ActorCritic(lay["total"] + 6, 139, 11, 5, "protoss", hidden_dim=64, entity_dim=32, goal_dim=6, state_goal_dim=3)
        contract = dict(
            hypothesis="t", w_sep=2.0, w_cover_fire=1.0, w_enemy_dmg=2.0,
            w_peel_loss=3.0, w_team_loss=2.0, w_time=0.02, w_success=2.0, w_fail=2.0,
            entropy_coef=0.01, trigger_hp_thresh=0.60, trigger_dist_thresh=0.55,
        )
        o, a = _dummy_obs(5, peel_low_hp=True)
        for mode in ("none", "peel_only", "cover_only", "both"):
            runner = ConcurrentRoleCoordinator(m_rg, m_cb, m_pl, contract, 2, torch.device("cpu"), role_mode=mode)
            runner.reset_envs([0, 1], np.stack([o, o]), np.stack([a, a]))
            acts = runner.act(np.stack([o, o]), np.stack([a, a]), [0, 1], deterministic=True)
            self.assertEqual(acts.shape, (2, 5))
            runner.on_terminal(0, o, a)
            tel = runner.get_env_telemetry(0)
            self.assertEqual(tel["role_mode"], mode)
            if mode != "none":
                self.assertEqual(tel["peel_triggers"], 1)

    def test_p3_coordinator_5v5_and_6v6(self):
        lay = get_obs_layout("protoss", 5)
        m_rg = EntityTransformerV41ActorCritic(lay["total"] + 5, 139, 11, 5, "protoss", hidden_dim=64, entity_dim=32, goal_dim=5, state_goal_dim=3)
        m_cb = EntityTransformerV41ActorCritic(lay["total"], 136, 11, 5, "protoss", hidden_dim=64, entity_dim=32)
        plan = dict(rationale="t", regroup_on_spread=True, regroup_on_compact=False, regroup_max_dist=99.0, early_contact_handover=True, use_specialist_on_weak=False)
        runner = P3CoordinatorRunner(plan, m_rg, m_cb, None, 2, torch.device("cpu"))
        for n in (5, 6):
            o, a = _dummy_obs(n)
            runner.reset_envs([0, 1], np.stack([o, o]), np.stack([a, a]))
            acts = runner.act(np.stack([o, o]), np.stack([a, a]), [0, 1], deterministic=True)
            self.assertEqual(acts.shape, (2, n))


if __name__ == "__main__":
    unittest.main()
