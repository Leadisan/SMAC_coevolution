"""Strict pure-CPU unit & counterexample tests for BiCoSkill V7 (fixing ALL 3 audited V6.2 defects!)."""
from __future__ import annotations

import tempfile
import unittest
from pathlib import Path
from typing import Any, Dict, List

import numpy as np
import torch
from jsonschema import Draft202012Validator

from paper_coev.coev_v41.networks_v41 import EntityTransformerV41ActorCritic
from paper_coev.coev_v5.protocol_v5 import FROZEN, sha
from paper_coev.coev_v62.context_dsl import default_when_predicate
from paper_coev.coev_v62.test_v62 import _MockLedgerEnv, _make_obs
from paper_coev.coev_v7.contracts_v7 import (
    FunctionalSkillWindowV7,
    canonical_contract_cross_role_parallel,
    canonical_contract_opening_pre,
    canonical_contract_phased_handover,
)
from paper_coev.coev_v7.coordinator_v7 import ContextSkillCoordinatorV7, RegisteredSkillV7
from paper_coev.coev_v7.diagnostics_v7 import (
    autonomous_qd_next_contract,
    build_strict_capability_card,
    context_plan_v7_schema,
    diagnose_active_plan_3way,
)
from paper_coev.coev_v7.trainer_v7 import (
    TeamAwareSkillTrainEnvV7,
    scan_counterfactual_bank_v7,
    train_functional_skill_ppo_v7,
    train_handover_aligned_successor_v7,
)
from paper_coev.vec_env import get_obs_layout


class TestV7FixesCPU(unittest.TestCase):
    def test_01_frozen_checksums_intact(self):
        for f, h in FROZEN.items():
            self.assertEqual(sha(f), h, f"Frozen file drifted: {f}")

    def test_02_counterexample_v62_defect1_active_eval_not_sorted_key_zero(self):
        """V6.2 Defect #1 regression test: `diagnose_active_plan_3way` MUST read `active_eval`, NEVER `sorted(keys)[0]`!"""
        def _mk(outcomes: List[int], fds: float, trig_fail: bool = False) -> Dict[str, Any]:
            eps = []
            for i, w in enumerate(outcomes):
                ev = [dict(slot_id="sk1", exit_reason="hp_drop_abort", local_success=False, allies_lost_in_window=1)] if (trig_fail and not w) else []
                eps.append(
                    dict(
                        ep_idx=i,
                        won=bool(w),
                        ep_return=14.0 if not w else 20.0,
                        ep_len=65,
                        opening_regime=dict(spawn_layout="compact", melee_count=1, rare_count=1, max_ally_spread=2.2),
                        bd=dict(engage_spread=0.22, focus_conc=0.70),
                        diag=dict(first_death_step=fds, multi_drop_steps=1),
                        planner_telemetry=dict(skill_events=ev),
                    )
                )
            return dict(n=len(outcomes), wins=sum(outcomes), outcomes=outcomes, episodes=eps)

        # Alphabetically first key `A_other` has fds=11.0; `active_plan` has fds=29.0!
        # Episode 0: A_other wins, active loses -> Type A (misrouted!)
        # Episode 1: BOTH lose, skill triggered -> Type B & Type C (common fail!)
        # Episode 2: BOTH win -> all_win
        ev_a = _mk([1, 0, 1], fds=11.0, trig_fail=False)
        ev_act = _mk([0, 0, 1], fds=29.0, trig_fail=True)

        diag = diagnose_active_plan_3way("Z_active_plan", ev_act, {"A_other": ev_a})
        self.assertEqual(diag["failure_counts"]["type_A_misrouted_library_solvable"], 1)
        self.assertEqual(diag["failure_counts"]["type_B_triggered_execution_or_handover"], 2)
        self.assertEqual(diag["failure_counts"]["type_C_true_common_fail"], 1)
        # MUST reflect Z_active_plan's fds=29.0, NOT A_other's fds=11.0!
        self.assertAlmostEqual(diag["type_C_common_fail_anatomy_by_cell"]["compact_balanced"]["mean_first_death_step"], 29.0, places=3)
        self.assertIn("A_other", diag["type_A_library_solvers"])
        self.assertEqual(diag["type_B_skill_failure_breakdown"]["sk1"]["exit_reasons"]["hp_drop_abort"], 2)

    def test_03_counterexample_v62_defect2_phased_handover_geom_nonzero_and_strict_verifier(self):
        """V6.2 Defect #2 regression test:
        1. `phased_handover` MUST have NON-ZERO `geom_term` when allies fan out to avoid splash!
        2. `phased_handover (first_contact_window)` MUST return `local_success == False` when an ally dies
           OR exits via `hp_drop_abort`, EVEN IF enemy damage >= 1.0!
        """
        ctr = canonical_contract_phased_handover(target_scope="compact_balanced", phase_kind="first_contact_window")
        ctr["handover"]["max_hp_drop_abort"] = 0.35

        # Case A: Allies fan out cleanly from 1.0 spacing to 2.2 spacing -> geom_term MUST be strictly > 0!
        o0 = _make_obs([(15.0, 15.0), (15.8, 15.0), (15.0, 15.8), (15.8, 15.8), (15.4, 15.4)], [1.0] * 5, [1, 0, 0, 0, 2], enemy_vis=True)
        o1 = _make_obs([(13.0, 13.0), (16.5, 13.0), (13.0, 16.5), (16.5, 16.5), (14.8, 14.8)], [1.0] * 5, [1, 0, 0, 0, 2], enemy_vis=True)
        win = FunctionalSkillWindowV7(ctr, o0, race="protoss")
        rew, done, info = win.step(o1, env_done=False)
        self.assertGreater(win.last_geom_term, 0.05, "phased_handover geom_term must be strictly positive when fanning out!")
        self.assertGreater(rew, 0.0)
        self.assertFalse(done)

        # Case B (V6.2's exact 90/90 fake-pass bug!): 1 ally dies + enemy took 1.0 damage -> MUST be local_success=False!
        o_die = _make_obs([(13.0, 13.0), (16.5, 13.0), (13.0, 16.5), (16.5, 16.5), (14.8, 14.8)], [1.0, 1.0, 1.0, 1.0, 0.0], [1, 0, 0, 0, 2], enemy_vis=True)
        win.cum_tracked_enemy_dmg = 1.5
        win.cum_focus_enemy_dmg = 1.5
        _, _, info_die = win.step(o_die, env_done=False)
        self.assertEqual(info_die["allies_lost_in_window"], 1)
        self.assertFalse(info_die["local_success"], "Strict V7 verifier MUST reject window with ally death!")

        # Case C: hp_drop_abort with 0 deaths -> MUST also return local_success=False!
        win2 = FunctionalSkillWindowV7(ctr, o0, race="protoss")
        o_drop = _make_obs([(13.0, 13.0), (16.5, 13.0), (13.0, 16.5), (16.5, 16.5), (14.8, 14.8)], [0.55] * 5, [1, 0, 0, 0, 2], enemy_vis=True)
        win2.cum_focus_enemy_dmg = 1.5
        _, done2, info_drop = win2.step(o_drop, env_done=False)
        self.assertTrue(done2)
        self.assertEqual(info_drop["exit_reason"], "hp_drop_abort")
        self.assertFalse(info_drop["local_success"], "Strict V7 verifier MUST reject hp_drop_abort!")

    def test_04_v7_schema_and_handover_aligned_successor_co_adaptation(self):
        """Verify multi-successor `context_plan_v7_schema` + live `train_handover_aligned_successor_v7` (100% steps, 0 dead slots)."""
        sch = context_plan_v7_schema(["k0_rally", "r1_phased"], ["succ_0_base", "coev_succ_r1"])
        sample = dict(
            diagnosis_summary="Fixing Type A routing and gating opening rally strictly on safe openings.",
            candidate_plans=[
                dict(
                    plan_name="v7_replan_test",
                    successor_id="coev_succ_r1",
                    rationale="Combine safe rally with compact first-contact burst on co-adapted successor.",
                    rules=[
                        dict(rule_id="r1", skill_id="k0_rally", support_mode="none", reset_successor_gru=False, when=default_when_predicate(["spread_balanced"])),
                    ],
                )
            ],
        )
        Draft202012Validator(sch).validate(sample)

        torch.manual_seed(9)
        lay = get_obs_layout("protoss", 5)
        bb = EntityTransformerV41ActorCritic(lay["total"], 98, 11, 5, race="protoss").eval()
        c_pre = canonical_contract_opening_pre(target_scope="spread_balanced")
        c_pre["skill_name"] = "k0_rally"
        c_pre["handover"]["reset_successor_gru"] = False
        reg = {"k0_rally": RegisteredSkillV7("k0_rally", c_pre, bb, None)}
        rules = [dict(rule_id="r_pre", skill_id="k0_rally", support_mode="none", reset_successor_gru=False, when=default_when_predicate(["spread_balanced"]))]

        with tempfile.TemporaryDirectory() as td:
            ckpt = Path(td) / "bb.pt"
            bb.save(ckpt)
            vec = _MockLedgerEnv(n_envs=4)
            res = train_handover_aligned_successor_v7(
                vec,
                ckpt,
                reg,
                rules,
                Path(td) / "succ_out",
                "v7_succ_mock",
                total_env_steps=32,
                rollout_len=8,
                ppo_epochs=1,
                num_mini_batch=2,
                warmup_critic_updates=1,
                seed=77,
                device=torch.device("cpu"),
            )
            self.assertEqual(res["dead_slots_in_mask"], 0)
            self.assertEqual(res["total_native_steps"], 32)
            self.assertEqual(vec.counts()["combat"], 32)
            self.assertGreater(res["skill_triggers_total"], 0)

    def test_05_v7_skill_trainer_and_qd_autonomous_explorer(self):
        torch.manual_seed(13)
        lay = get_obs_layout("protoss", 5)
        bb = EntityTransformerV41ActorCritic(lay["total"], 98, 11, 5, race="protoss").eval()
        c_pre = canonical_contract_opening_pre(target_scope="spread_balanced")
        c_pre["skill_name"] = "v7_rally"
        c_pre["handover"]["reset_successor_gru"] = False

        with tempfile.TemporaryDirectory() as td:
            ckpt = Path(td) / "bb.pt"
            bb.save(ckpt)
            vec = _MockLedgerEnv(n_envs=4)
            bank = scan_counterfactual_bank_v7(vec, bb, {}, [], "spread_balanced", bank_size=8, seed=101, device=torch.device("cpu"))
            env = TeamAwareSkillTrainEnvV7(vec, bb, c_pre, counterfactual_bank=bank, delta_v_weight=1.0, device=torch.device("cpu"), seed=202)
            res = train_functional_skill_ppo_v7(
                env, ckpt, Path(td) / "sk", "v7_sk_mock", total_skill_steps=32, local_warmup_native_steps=16, rollout_len=4, ppo_epochs=1, warmup_critic_updates=1, device=torch.device("cpu")
            )
            self.assertEqual(res["audit"]["dead_slots_in_train_mask"], 0)

        # Verify autonomous QD explorer covers all 4 distinct skill classes across rounds 1..4!
        dummy_ev = dict(
            episodes=[
                dict(won=False, opening_regime=dict(spawn_layout="spread", melee_count=1, rare_count=0, max_ally_spread=20.0)),
                dict(won=False, opening_regime=dict(spawn_layout="compact", melee_count=1, rare_count=1, max_ally_spread=2.0)),
            ]
        )
        classes = [autonomous_qd_next_contract(r, dummy_ev)["skill_class"] for r in (1, 2, 3, 4)]
        self.assertEqual(classes, ["opening_pre", "cross_role_parallel", "role_specialist", "phased_handover"])


if __name__ == "__main__":
    unittest.main()
