"""Strict pure-CPU unit & counterexample tests for BiCoSkill V7.1 (verifying ALL `20261218_v7_precheck` fixes!)."""
from __future__ import annotations

import tempfile
import unittest
from pathlib import Path
from typing import Any, Dict, List

import numpy as np
import torch

from paper_coev.coev_v41.networks_v41 import EntityTransformerV41ActorCritic
from paper_coev.coev_v5.protocol_v5 import FROZEN, sha
from paper_coev.coev_v62.context_dsl import default_when_predicate
from paper_coev.coev_v62.test_v62 import _MockLedgerEnv, _make_obs
from paper_coev.coev_v71.contracts_v71 import (
    FunctionalSkillWindowV71,
    canonical_contract_opening_pre,
    canonical_contract_phased_handover,
    canonical_contract_role_specialist,
    validate_contract_semantics_v71,
)
from paper_coev.coev_v71.coordinator_v71 import RegisteredSkillV71
from paper_coev.coev_v71.diagnostics_v71 import (
    autonomous_qd_next_contract,
    build_strict_capability_card_v71,
    diagnose_active_plan_3way_v71,
)
from paper_coev.coev_v71.trainer_v71 import (
    TeamAwareSkillTrainEnvV71,
    scan_counterfactual_bank_v71,
    train_functional_skill_ppo_v71,
    train_handover_aligned_successor_v71,
)
from paper_coev.vec_env import get_obs_layout


def _set_enemy_slot(obs: np.ndarray, slot: int, vis: bool, hp: float, shield: float = 0.0) -> None:
    lay = get_obs_layout("protoss", 5)
    base = lay["enemy_start"] + slot * lay["enemy_feat"]
    if vis:
        obs[:, base + 0] = 1.0  # attackable / visible flag
        obs[:, base + 1] = 0.5  # dist
        obs[:, base + 2] = 0.2
        obs[:, base + 3] = 0.2
        obs[:, base + 4] = hp
        obs[:, base + 5] = shield
    else:
        obs[:, base : base + lay["enemy_feat"]] = 0.0


def _mk_eval(
    outcomes: List[int],
    fds: float,
    skill_events_by_ep: Dict[int, List[Dict[str, Any]]],
    ep_order: List[int] | None = None,
    act_hash_prefix: str = "h",
) -> Dict[str, Any]:
    idxs = ep_order if ep_order is not None else list(range(len(outcomes)))
    eps = []
    for pos, i in enumerate(idxs):
        w = outcomes[pos]
        eps.append(
            dict(
                ep_idx=i,
                initial_state_hash=f"state_{i:04d}",
                won=bool(w),
                ep_return=14.0 if not w else 20.0,
                ep_len=65,
                opening_regime=dict(spawn_layout="compact", melee_count=1, rare_count=1, max_ally_spread=2.2),
                bd=dict(engage_spread=0.22, focus_conc=0.70),
                diag=dict(first_death_step=fds, multi_drop_steps=1),
                planner_telemetry=dict(
                    opening_precall_features=dict(
                        cell="compact_balanced",
                        max_ally_spread=2.2,
                        midline_margin=4.0,
                        isolated_dist=1.5,
                        melee_count=1,
                        rare_count=1,
                        enemy_visible_t0=False,
                    ),
                    skill_events=skill_events_by_ep.get(pos, []),
                    actions_sha256=f"{act_hash_prefix}_{i:04d}",
                ),
            )
        )
    return dict(n=len(outcomes), wins=sum(outcomes), outcomes=outcomes, episodes=eps)


class TestV71PrecheckCounterexamplesCPU(unittest.TestCase):
    def test_01_frozen_checksums_intact(self):
        for f, h in FROZEN.items():
            self.assertEqual(sha(f), h, f"Frozen file drifted: {f}")

    def test_02_counterexample_disappearing_low_hp_enemy_zero_kills_zero_reward(self):
        """GPT `20261218_v7_precheck` Counterexample #1:
        Same low-HP enemy leaves vision and re-enters TWICE with ZERO tracked damage:
          - MUST record `enemy_kills_in_window == 0`
          - MUST record `unknown_disappear_events == 2`
          - MUST return `local_success == False`
          - MUST give `shaping == 0.0` on disappear steps!
        """
        ctr = canonical_contract_phased_handover(target_scope="compact_balanced", phase_kind="first_contact_window")
        pts = [(13.0, 13.0), (16.5, 13.0), (13.0, 16.5), (16.5, 16.5), (14.8, 14.8)]
        o_vis = _make_obs(pts, [1.0] * 5, [1, 0, 0, 0, 2], enemy_vis=False)
        _set_enemy_slot(o_vis, 0, vis=True, hp=0.20, shield=0.0)
        o_gone = _make_obs(pts, [1.0] * 5, [1, 0, 0, 0, 2], enemy_vis=False)

        win = FunctionalSkillWindowV71(ctr, o_vis, race="protoss")
        r1, _, i1 = win.step(o_gone, env_done=False)  # leave #1
        r2, _, i2 = win.step(o_vis, env_done=False)   # re-enter
        r3, _, i3 = win.step(o_gone, env_done=False)  # leave #2

        self.assertEqual(i3["enemy_kills_in_window"], 0, "Disappearing enemy must NEVER count as kill!")
        self.assertEqual(i3["unknown_disappear_events"], 2)
        self.assertEqual(i3["cum_tracked_enemy_dmg"], 0.0)
        self.assertFalse(i3["local_success"], "Zero tracked damage must NEVER pass local verifier!")
        self.assertAlmostEqual(r1, 0.0, places=6)
        self.assertAlmostEqual(r3, 0.0, places=6)

        # Confirmed kill observed while visible -> counted AT MOST ONCE per slot!
        o_dead = _make_obs(pts, [1.0] * 5, [1, 0, 0, 0, 2], enemy_vis=False)
        _set_enemy_slot(o_dead, 0, vis=True, hp=0.0, shield=0.0)
        win.step(o_vis, env_done=False)
        _, _, i_kill1 = win.step(o_dead, env_done=False)
        self.assertEqual(i_kill1["enemy_kills_in_window"], 1)
        win.step(o_vis, env_done=False)
        _, _, i_kill2 = win.step(o_dead, env_done=False)
        self.assertEqual(i_kill2["enemy_kills_in_window"], 1, "Same slot must be deduplicated!")

    def test_03_counterexample_unexecutable_role_trigger_combo_blocked(self):
        """GPT `20261218_v7_precheck` Counterexample #2:
        `role_specialist + trigger='ranged_on_contact' + primary_role='pressured_ranged'` MUST raise ValueError!
        """
        bad = canonical_contract_role_specialist(target_scope="compact_balanced")
        bad["trigger"]["kind"] = "ranged_on_contact"
        bad["roles"]["primary_role"] = "pressured_ranged"
        with self.assertRaises(ValueError):
            validate_contract_semantics_v71(bad)

        # And all 4 autonomous QD contracts MUST pass strict validation!
        dummy_ev = dict(
            episodes=[
                dict(won=False, opening_regime=dict(spawn_layout="spread", melee_count=1, rare_count=0, max_ally_spread=20.0)),
                dict(won=False, opening_regime=dict(spawn_layout="compact", melee_count=1, rare_count=1, max_ally_spread=2.0)),
            ]
        )
        for r in (1, 2, 3, 4):
            validate_contract_semantics_v71(autonomous_qd_next_contract(r, dummy_ev))

    def test_04_counterexample_b1_vs_b2_separation_and_paired_mismatch_rejection(self):
        """GPT `20261218_v7_precheck` Counterexamples #3 & #4:
        1. Locally successful zero-death skill in a lost battle -> `type_B2_local_ok_team_lost`, NOT `B1`!
        2. Swapped episode order in `diagnose_active_plan_3way_v71` or `build_strict_capability_card_v71` -> AssertionError!
        """
        ev_act = _mk_eval(
            outcomes=[0, 0, 1],
            fds=27.0,
            skill_events_by_ep={
                0: [dict(slot_id="sk1", exit_reason="horizon_done", local_success=True, allies_lost_in_window=0)],
                1: [dict(slot_id="sk1", exit_reason="hp_drop_abort", local_success=False, allies_lost_in_window=1)],
            },
            act_hash_prefix="act",
        )
        ev_other = _mk_eval(outcomes=[1, 0, 1], fds=11.0, skill_events_by_ep={}, act_hash_prefix="oth")
        diag = diagnose_active_plan_3way_v71("Z_active", ev_act, {"A_other": ev_other})
        self.assertEqual(diag["failure_counts"]["type_B1_local_fail_or_abort"], 1)
        self.assertEqual(diag["failure_counts"]["type_B2_local_ok_team_lost"], 1)
        self.assertEqual(diag["failure_counts"]["type_A_misrouted_library_solvable"], 1)
        self.assertEqual(diag["failure_counts"]["type_C_true_common_fail"], 1)
        self.assertAlmostEqual(diag["type_C_common_fail_anatomy_by_cell"]["compact_balanced"]["mean_first_death_step"], 27.0, places=3)
        self.assertIn("A_other", diag["precall_x_plan_cross_table"]["compact_balanced"])

        # Provenance-stamped card & action_changed_episodes
        card = build_strict_capability_card_v71(
            ev_other,
            ev_act,
            "sk1",
            "phased_handover",
            "compact_balanced",
            successor_id="coev_succ_r1",
            successor_sha="abcdef1234567890",
            reference_plan_name="coev_succ_r1_bare",
            rule_spec=dict(rule_id="r1", skill_id="sk1"),
        )
        self.assertEqual(card["provenance"]["successor_id"], "coev_succ_r1")
        self.assertEqual(card["action_changed_episodes"], 3)

        # Swapped episode order MUST raise AssertionError!
        ev_swapped = _mk_eval(outcomes=[1, 0, 1], fds=11.0, skill_events_by_ep={}, ep_order=[1, 0, 2])
        with self.assertRaises(AssertionError):
            diagnose_active_plan_3way_v71("Z_active", ev_act, {"A_swapped": ev_swapped})
        with self.assertRaises(AssertionError):
            build_strict_capability_card_v71(
                ev_swapped,
                ev_act,
                "sk1",
                "phased_handover",
                "compact_balanced",
                successor_id="s",
                successor_sha="0" * 16,
                reference_plan_name="b",
                rule_spec={},
            )

    def test_05_counterexample_hard_budget_cap_and_genuine_team_actor_updates(self):
        """GPT `20261218_v7_precheck` Counterexample #5:
        `train_functional_skill_ppo_v71` MUST:
          - stay within `hard_native_cap + n_envs` (no +35% overshoot!)
          - achieve `team_actor_updates >= 1` AND `actor_tensors_changed > 0`
          - compute `train_team_wr` strictly over Phase-2 `team_completed_windows`!
        """
        torch.manual_seed(13)
        lay = get_obs_layout("protoss", 5)
        bb = EntityTransformerV41ActorCritic(lay["total"], 98, 11, 5, race="protoss").eval()
        c_pre = canonical_contract_opening_pre(target_scope="spread_balanced")
        c_pre["skill_name"] = "v71_rally_test"
        c_pre["handover"]["reset_successor_gru"] = False

        with tempfile.TemporaryDirectory() as td:
            ckpt = Path(td) / "bb.pt"
            bb.save(ckpt)
            vec = _MockLedgerEnv(n_envs=4)
            bank = scan_counterfactual_bank_v71(vec, bb, {}, [], "spread_balanced", bank_size=6, max_scan_steps=200, seed=101, device=torch.device("cpu"))
            cap = 260
            env = TeamAwareSkillTrainEnvV71(
                vec,
                bb,
                c_pre,
                counterfactual_bank=bank,
                delta_v_weight=1.0,
                hard_native_cap=cap,
                device=torch.device("cpu"),
                seed=202,
            )
            res = train_functional_skill_ppo_v71(
                env,
                ckpt,
                Path(td) / "sk",
                "v71_sk_mock",
                total_skill_steps=4096,
                local_warmup_native_steps=48,
                rollout_len=4,
                ppo_epochs=1,
                warmup_critic_updates=1,
                device=torch.device("cpu"),
            )
            self.assertEqual(res["audit"]["dead_slots_in_train_mask"], 0)
            self.assertLessEqual(res["audit"]["total_native_steps_env"], cap + 4, "Exceeded hard native cap!")
            self.assertGreaterEqual(res["team_actor_updates"], 1, "Must achieve genuine team-reward actor updates!")
            self.assertGreater(res["actor_tensors_changed"], 0, "Actor weights must genuinely move!")
            self.assertGreater(res["audit"]["team_completed_windows"], 0)
            self.assertEqual(res["audit"]["completed_windows"], res["audit"]["local_completed_windows"] + res["audit"]["team_completed_windows"])

    def test_06_successor_exact_budget_and_trial_triggers(self):
        torch.manual_seed(19)
        lay = get_obs_layout("protoss", 5)
        bb = EntityTransformerV41ActorCritic(lay["total"], 98, 11, 5, race="protoss").eval()
        c_pre = canonical_contract_opening_pre(target_scope="spread_balanced")
        c_pre["skill_name"] = "k0_rally"
        c_pre["handover"]["reset_successor_gru"] = False
        reg = {"k0_rally": RegisteredSkillV71("k0_rally", c_pre, bb, None)}
        rules = [dict(rule_id="r_pre", skill_id="k0_rally", support_mode="none", reset_successor_gru=False, when=default_when_predicate(["spread_balanced"]))]

        with tempfile.TemporaryDirectory() as td:
            ckpt = Path(td) / "bb.pt"
            bb.save(ckpt)
            vec = _MockLedgerEnv(n_envs=4)
            res = train_handover_aligned_successor_v71(
                vec,
                ckpt,
                reg,
                rules,
                Path(td) / "succ_out",
                "v71_succ_mock",
                total_env_steps=44,  # intentionally non-multiple of rollout_len*n_envs=32 to test exact tail batch!
                rollout_len=8,
                ppo_epochs=1,
                num_mini_batch=2,
                warmup_critic_updates=1,
                seed=77,
                device=torch.device("cpu"),
            )
            self.assertEqual(res["dead_slots_in_mask"], 0)
            self.assertEqual(res["total_native_steps"], 44)
            self.assertEqual(vec.counts()["combat"], 44)
            self.assertGreater(res["actor_updates"], 0)
            self.assertGreater(res["actor_tensors_changed"], 0)
            self.assertGreater(res["trial_triggers_by_skill"].get("k0_rally", 0), 0)


if __name__ == "__main__":
    unittest.main()
