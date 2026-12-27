"""Pure-CPU Unit & Counterexample Tests for BiCoSkill V8 (Zero-Backbone Multi-Group Repeatable Co-Evolution)."""
from __future__ import annotations

import tempfile
import unittest
from pathlib import Path

import numpy as np
import torch
from jsonschema import Draft202012Validator

from paper_coev.coev_v5.protocol_v5 import FROZEN, sha
from paper_coev.coev_v62.test_v62 import _MockLedgerEnv, _make_obs
from paper_coev.coev_v71.test_v71 import _set_enemy_slot
from paper_coev.coev_v8.policy_v8 import SkillConditionedEntityPolicyV8
from paper_coev.coev_v8.primitives_v8 import (
    BASE_NEURAL_SKILLS_V8,
    GOAL_DIM_V8,
    compute_agent_goal_features_v8,
    extract_live_team_state_v8,
)
from paper_coev.coev_v8.scheduler_v8 import (
    TeamSkillSchedulerV8,
    default_neural_kbase_program_v8,
    default_primitive_program_v8,
    tactical_program_v8_schema,
)
from paper_coev.coev_v8.skill_tasks_v8 import (
    DeduplicatedSubgoalRewardTrackerV8,
    autonomous_qd_task_v8,
    insert_trial_rule_into_program_v8,
    validate_skill_task_v8,
)
from paper_coev.coev_v8.trainer_v8 import (
    collect_primitive_demos_and_bc_v8,
    train_multi_skill_ppo_v8,
)
from paper_coev.vec_env import get_obs_layout


class TestBiCoSkillV8CPU(unittest.TestCase):
    def test_01_frozen_checksums_intact(self):
        for f, h in FROZEN.items():
            self.assertEqual(sha(f), h)

    def test_02_parallel_multi_group_and_repeatable_invocation_zero_backbone(self):
        """Verify disjoint parallel group execution (>= 2 distinct skills on same step) + repeatable re-invocation + 0 backbone!"""
        prog = default_primitive_program_v8()
        Draft202012Validator(tactical_program_v8_schema(["prim_regroup_centroid", "prim_search_advance", "prim_focus_fire", "prim_kite_cooldown", "prim_frontline_screen", "prim_peel_retreat"])).validate(
            dict(diagnosis_summary="Testing valid V8 multi-group tactical program schema.", candidate_programs=[prog])
        )

        sched = TeamSkillSchedulerV8(prog, {}, None, n_envs=1, device=torch.device("cpu"))
        pts_spread = [(4.0, 4.0), (20.0, 20.0), (14.0, 14.0), (15.0, 14.0), (14.0, 15.0)]
        pts_combat = [(14.0, 14.0), (14.8, 14.0), (14.0, 14.8), (15.0, 14.8), (14.5, 14.5)]
        avail = np.ones((1, 5, 11), dtype=np.float32)

        # Step 0: dispersed pre-contact -> regroup
        o0 = _make_obs(pts_spread, [1.0] * 5, [1, 0, 0, 0, 2], enemy_vis=False)
        sched.reset_envs([0], o0[None], avail)
        sched.act(o0[None], avail, [0])

        # Step 1: contact with pressured ranged (unit 4 Colossus at hp=0.45, enemy dist=0.35) -> peel + frontline + focus IN PARALLEL!
        o1 = _make_obs(pts_combat, [1.0, 1.0, 1.0, 1.0, 0.45], [1, 0, 0, 0, 2], enemy_vis=True, enemy_dist=0.35)
        sched.act(o1[None], avail, [0])

        # Step 2..5: safe combat (all hp=1.0) -> frontline + kite_cooldown
        o2 = _make_obs(pts_combat, [1.0] * 5, [1, 0, 0, 0, 2], enemy_vis=True, enemy_dist=0.70)
        for _ in range(4):
            sched.act(o2[None], avail, [0])

        # Step 6: pressured ranged AGAIN -> peel RE-TRIGGERS (proving repeatable invocation > 1!)
        sched.act(o1[None], avail, [0])

        tel = sched.get_env_telemetry(0)
        self.assertEqual(tel["backbone_agent_steps"], 0)
        self.assertGreater(tel["parallel_group_steps"], 0, "Must execute multiple skills in parallel!")
        self.assertGreaterEqual(tel["skill_invocation_counts"].get("prim_peel_retreat", 0), 2, "Skills must be repeatable!")

    def test_03_policy_v8_variable_n_units_5v5_and_zeroshot_6v6(self):
        """Verify unified `SkillConditionedEntityPolicyV8` forward works on BOTH 5v5 AND zero-shot 6v6!"""
        lay5 = get_obs_layout("protoss", 5)
        lay6 = get_obs_layout("protoss", 6)
        pol = SkillConditionedEntityPolicyV8(lay5["total"], 98, 11, 5, race="protoss").eval()

        # 5v5 forward
        obs5 = torch.randn(5, lay5["total"])
        av5 = torch.ones(5, 11)
        la5 = torch.zeros(5, 11)
        z5 = torch.tensor([0, 1, 2, 4, 5], dtype=torch.long)
        r5 = torch.tensor([0, 1, 2, 3, 4], dtype=torch.long)
        g5 = torch.randn(5, GOAL_DIM_V8)
        h5 = torch.zeros(1, 5, pol.hidden_dim)
        a5, _, _, h5n, _ = pol.act_step(obs5, av5, la5, z5, r5, g5, h5, deterministic=True)
        self.assertEqual(a5.shape, (5,))

        # Zero-shot 6v6 forward (different obs_dim & n_actions=12!)
        obs6 = torch.randn(6, lay6["total"])
        av6 = torch.ones(6, 12)
        la6 = torch.zeros(6, 12)
        z6 = torch.tensor([0, 1, 2, 3, 4, 5], dtype=torch.long)
        r6 = torch.tensor([0, 1, 2, 3, 4, 5], dtype=torch.long)
        g6 = torch.randn(6, GOAL_DIM_V8)
        h6 = torch.zeros(1, 6, pol.hidden_dim)
        a6, _, _, h6n, _ = pol.act_step(obs6, av6, la6, z6, r6, g6, h6, deterministic=True)
        self.assertEqual(a6.shape, (6,))

    def test_04_deduplicated_kill_tracking_and_task_semantic_validation(self):
        """Disappearing low-HP enemy MUST NEVER be counted as a kill; invalid role/trigger combo MUST fail validation!"""
        pts = [(13.0, 13.0), (16.5, 13.0), (13.0, 16.5), (16.5, 16.5), (14.8, 14.8)]
        av = np.ones((5, 11), dtype=np.float32)
        o_vis = _make_obs(pts, [1.0] * 5, [1, 0, 0, 0, 2], enemy_vis=False)
        _set_enemy_slot(o_vis, 0, vis=True, hp=0.20, shield=0.0)
        o_gone = _make_obs(pts, [1.0] * 5, [1, 0, 0, 0, 2], enemy_vis=False)

        trk = DeduplicatedSubgoalRewardTrackerV8(1)
        st_vis = extract_live_team_state_v8(o_vis, av, step_idx=0, first_contact_step=0, opening_cell="compact_balanced")
        st_gone = extract_live_team_state_v8(o_gone, av, step_idx=1, first_contact_step=0, opening_cell="compact_balanced")
        trk.reset_env(0, o_vis, st_vis)
        trk.compute_step_shaping(0, o_gone, st_gone, ["sk_focus_fire"] * 5, np.zeros(5, dtype=np.int64), av, {"sk_focus_fire": "focus_burst"})
        trk.compute_step_shaping(0, o_vis, st_vis, ["sk_focus_fire"] * 5, np.zeros(5, dtype=np.int64), av, {"sk_focus_fire": "focus_burst"})
        trk.compute_step_shaping(0, o_gone, st_gone, ["sk_focus_fire"] * 5, np.zeros(5, dtype=np.int64), av, {"sk_focus_fire": "focus_burst"})
        self.assertEqual(trk.confirmed_kills[0], 0)
        self.assertEqual(trk.unknown_disappears[0], 2)

        # Autonomous QD tasks (rounds 1..3) MUST all pass strict validation!
        dummy_ev = dict(
            episodes=[
                dict(won=False, opening_regime=dict(spawn_layout="spread", melee_count=1, rare_count=0, max_ally_spread=20.0)),
                dict(won=False, opening_regime=dict(spawn_layout="compact", melee_count=1, rare_count=1, max_ally_spread=2.0)),
            ]
        )
        for r in (1, 2, 3):
            t = autonomous_qd_task_v8(r, dummy_ev, BASE_NEURAL_SKILLS_V8)
            validate_skill_task_v8(t, BASE_NEURAL_SKILLS_V8)

        # Bad task: target_group='isolated_ally' without require_isolated_ally=True MUST raise ValueError!
        bad = autonomous_qd_task_v8(1, dummy_ev, BASE_NEURAL_SKILLS_V8)
        bad["trigger_hints"]["require_isolated_ally"] = False
        with self.assertRaises(ValueError):
            validate_skill_task_v8(bad, BASE_NEURAL_SKILLS_V8)

    def test_05_bc_init_and_zero_forgetting_new_skill_rl_and_handover(self):
        """End-to-end pure-CPU mock run verifying:
          1. Primitive BC builds BOTH `v8_bc_init.pt` AND `gen_bc_init.pt`;
          2. New skill exploration with `freeze_shared=True` achieves `max_frozen_skill_drift == 0.0` AND moves new adapter;
          3. Joint multi-skill handover adaptation hits exact steps with `dead_slots_in_mask == 0`!
        """
        with tempfile.TemporaryDirectory() as td:
            td_p = Path(td)
            vec = _MockLedgerEnv(n_envs=4)
            bc = collect_primitive_demos_and_bc_v8(vec, td_p / "bc", demo_steps=64, bc_epochs=2, batch_seqs=8, chunk_len=4, seed=11, device=torch.device("cpu"))
            self.assertTrue(Path(bc["v8_bc_ckpt"]).exists())
            self.assertTrue(Path(bc["gen_bc_ckpt"]).exists())

            skill_to_slot = {sid: i for i, sid in enumerate(BASE_NEURAL_SKILLS_V8)}
            skill_to_slot["sk_new_r1"] = 6
            archs = {sid: "focus_burst" for sid in skill_to_slot}
            archs["sk_new_r1"] = "cooldown_kite_tempo"

            # Insert a new skill that ALWAYS triggers on all cells so it gets guaranteed actor updates in mock env!
            dummy_ev = dict(episodes=[dict(won=False, opening_regime=dict(spawn_layout="spread", melee_count=1, rare_count=0, max_ally_spread=20.0))])
            task = autonomous_qd_task_v8(3, dummy_ev, BASE_NEURAL_SKILLS_V8)
            task["target_cells"] = ["compact_balanced", "compact_melee", "spread_balanced", "spread_melee"]
            task["active_phase"] = "any"
            prog = insert_trial_rule_into_program_v8(default_neural_kbase_program_v8(), "sk_new_r1", task)

            vec2 = _MockLedgerEnv(n_envs=4)
            ex = train_multi_skill_ppo_v8(
                vec2, Path(bc["v8_bc_ckpt"]), prog, skill_to_slot, ["sk_new_r1"], archs, td_p / "ex", "v8_ex_mock",
                freeze_shared=True, warm_copy_from=("sk_kite_cooldown", "sk_new_r1"),
                total_env_steps=48, rollout_len=4, ppo_epochs=1, warmup_critic_updates=1, device=torch.device("cpu"),
            )
            self.assertEqual(ex["max_frozen_skill_drift"], 0.0, "Old skills MUST have exact 0.0 drift!")
            self.assertGreater(ex["actor_updates"], 0, "New skill MUST receive real actor updates!")
            self.assertGreater(ex["trainable_max_delta"], 0.0, "New skill adapter weights MUST move!")
            self.assertEqual(ex["total_native_steps"], 48)
            self.assertEqual(ex["dead_slots_in_mask"], 0)

            vec3 = _MockLedgerEnv(n_envs=4)
            ho = train_multi_skill_ppo_v8(
                vec3, Path(ex["ckpt"]), prog, skill_to_slot, list(skill_to_slot.keys()), archs, td_p / "ho", "v8_ho_mock",
                freeze_shared=False, total_env_steps=32, rollout_len=4, ppo_epochs=1, warmup_critic_updates=1, device=torch.device("cpu"),
            )
            self.assertEqual(ho["total_native_steps"], 32)
            self.assertEqual(ho["dead_slots_in_mask"], 0)
            self.assertGreater(ho["actor_updates"], 0)

    def test_06_adapter_norm_bounded_and_critic_zero_actor_grad(self):
        """Regression test:
        1. Critic value loss MUST produce EXACTLY 0.0 gradient on `z_embed`, `r_embed`, `g_enc` (detached `cond`).
        2. `_SkillResidualAdapter` output `h_out` MUST stay LayerNorm-bounded even under huge adapter weights!
        """
        lay5 = get_obs_layout("protoss", 5)
        pol = SkillConditionedEntityPolicyV8(lay5["total"], 98, 11, 5, race="protoss")
        pol.train()
        T, B = 4, 6
        obs = torch.randn(T, B, lay5["total"])
        st = torch.randn(T, B, 98)
        la = torch.zeros(T, B, 11)
        aid = torch.eye(5)[torch.arange(B) % 5].unsqueeze(0).expand(T, B, 5)
        z = torch.randint(0, 6, (T, B))
        r = torch.randint(0, 5, (T, B))
        g = torch.randn(T, B, GOAL_DIM_V8)
        ha = torch.zeros(1, B, pol.hidden_dim)
        hc = torch.zeros(1, B, pol.hidden_dim)
        m = torch.ones(T, B, 1)

        _logits, vals = pol.forward_sequence(obs, la, z, r, g, ha, m, state=st, agent_id=aid, h_c_init=hc)
        loss = vals.pow(2).mean()
        pol.zero_grad()
        loss.backward()
        for name, mod in [("z_embed", pol.z_embed), ("r_embed", pol.r_embed), ("g_enc", pol.g_enc)]:
            for p in mod.parameters():
                if p.grad is not None:
                    self.assertEqual(float(p.grad.abs().max().item()), 0.0, f"Critic leaked grad into {name}!")

        # Stress test adapter norm bounding under 50x inflated weights
        with torch.no_grad():
            for p in pol.skill_adapters[4].net.parameters():
                p.mul_(50.0)
            h_in = torch.randn(16, pol.hidden_dim)
            c_in = torch.randn(16, pol.cond_dim)
            h_out, md = pol.skill_adapters[4](h_in, c_in)
            self.assertLess(float(h_out.norm(dim=-1).max().item()), 40.0, "Adapter h_out norm exploded!")
            self.assertLessEqual(float(md.abs().max().item()), 4.01, "Adapter move_delta exceeded tanh bound!")


if __name__ == "__main__":
    unittest.main()
