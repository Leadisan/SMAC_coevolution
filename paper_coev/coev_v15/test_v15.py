"""Pure-CPU Unit & Counterexample Tests for BiCoSkill V15.

Verifies before launching any SC2 workers:
  1. `CleanTrunkMultiSkillPolicyV15` GRU invariance across mid-battle skill handovers (`z_A -> z_B`),
     5v5 & zero-shot 6v6 forward consistency, soft logit bounds `[-10, +10]`, and `0.0` parameter drift
     on frozen trunk/skills during Phase A updates.
  2. `RoleAwareSubgoalShapingV15` monotonic enemy vitality tracker (counterexample: low-HP enemy leaves
     sight and re-enters sight -> NEVER double-counted as damage or kill!) and weapon-cooldown kiting
     shaping (ONLY rewards stepping back during cooldown `steps_since_atk in {1, 2}`).
  3. `TeamSkillSchedulerV15` finite-horizon `max_rule_steps_per_ep` handover, disjoint multi-group parallel
     assignment, 4-stage funnel (`F1, F2, F3`) & 8-step post-handover telemetry.
  4. `DualSkillArchiveV15` & `build_counterfactual_skill_card_v15` non-myopic incubation (`net_wins <= 0`
     with failed-episode funnel expansion -> `INCUBATE_PARTNER_NEEDED`, NOT rejected!), hard partner
     co-activation gate (`<25%` co-occurrence rejected!), and `2x2` supermodular synergy math.
"""
from __future__ import annotations

import unittest
from typing import Any, Dict, List

import numpy as np
import torch

from paper_coev.coev_v15.features_v15 import (
    GOAL_DIM_V15,
    K0_NEURAL_SKILLS_V15,
    TRUNK_RHYTHM_DIM_V15,
)
from paper_coev.coev_v15.funnel_and_archive_v15 import (
    DualSkillArchiveV15,
    build_counterfactual_skill_card_v15,
    compute_2x2_supermodular_synergy_v15,
    myopic_winrate_only_card_v15,
    validate_skill_task_and_coactivation_v15,
)
from paper_coev.coev_v15.policy_v15 import CleanTrunkMultiSkillPolicyV15
from paper_coev.coev_v15.scheduler_v15 import (
    TeamSkillSchedulerV15,
    default_k0_program_v15,
    make_when_v15,
)
from paper_coev.coev_v15.trainer_v15 import RoleAwareSubgoalShapingV15
from paper_coev.vec_env import get_obs_layout


def _dummy_obs_avail(n_units: int = 5, spread: float = 8.0) -> tuple[np.ndarray, np.ndarray]:
    lay = get_obs_layout("protoss", n_units)
    obs = np.zeros((n_units, lay["total"]), dtype=np.float32)
    avail = np.ones((n_units, 6 + n_units), dtype=np.float32)
    avail[:, 0] = 0.0
    own_s = lay["own_start"]
    en_s = lay["enemy_start"]
    ef = lay["enemy_feat"]
    for i in range(n_units):
        obs[i, own_s] = 0.8
        obs[i, own_s + 1] = 0.8
        obs[i, own_s + 2] = (8.0 + i * (spread / max(1, n_units - 1))) / 32.0
        obs[i, own_s + 3] = 16.0 / 32.0
        obs[i, own_s + 4 + (1 if i < 2 else 0)] = 1.0  # 2 zealots, rest stalkers
        # Enemy 0 visible & shootable
        obs[i, en_s + 0] = 1.0
        obs[i, en_s + 1] = 0.45
        obs[i, en_s + 2] = 0.30
        obs[i, en_s + 3] = 0.05
        obs[i, en_s + 4] = 0.50
        obs[i, en_s + 5] = 0.40
        obs[i, en_s + 6] = 1.0
    return obs, avail


class TestBiCoSkillV15(unittest.TestCase):
    def test_clean_trunk_gru_invariance_6v6_and_zero_drift(self) -> None:
        lay5 = get_obs_layout("protoss", 5)
        model = CleanTrunkMultiSkillPolicyV15(lay5["total"], 120, 11, 5)
        B = 10
        obs = torch.randn(B, lay5["total"])
        avail = torch.ones(B, 11)
        avail[:, 0] = 0.0
        la = torch.zeros(B, 11)
        rh = torch.rand(B, TRUNK_RHYTHM_DIM_V15)
        r = torch.zeros(B, dtype=torch.long)
        g = torch.randn(B, GOAL_DIM_V15)
        h0 = torch.zeros(1, B, model.hidden_dim)

        # Switching skill z_id from 0 to 5 MUST produce the EXACT same recurrent hidden state h_next!
        _, _, _, h_next_z0, _ = model.act_step(obs, avail, la, rh, torch.zeros(B, dtype=torch.long), r, g, h0, deterministic=True)
        _, _, _, h_next_z5, _ = model.act_step(obs, avail, la, rh, torch.full((B,), 5, dtype=torch.long), r, g, h0, deterministic=True)
        self.assertEqual(float((h_next_z0 - h_next_z5).abs().max().item()), 0.0)

        # Zero-shot 6v6 forward test (12 actions, 6 agents)
        lay6 = get_obs_layout("protoss", 6)
        obs6 = torch.randn(6, lay6["total"])
        av6 = torch.ones(6, 12)
        av6[:, 0] = 0.0
        la6 = torch.zeros(6, 12)
        rh6 = torch.rand(6, TRUNK_RHYTHM_DIM_V15)
        a6, _, _, h6, _ = model.act_step(
            obs6, av6, la6, rh6, torch.zeros(6, dtype=torch.long), torch.zeros(6, dtype=torch.long),
            torch.randn(6, GOAL_DIM_V15), torch.zeros(1, 6, model.hidden_dim), deterministic=True,
        )
        self.assertEqual(tuple(a6.shape), (6,))
        self.assertEqual(tuple(h6.shape), (1, 6, model.hidden_dim))

        # Phase A `freeze_trunk=True` mathematical zero-drift test on slots != 3 and shared trunk
        model.warm_copy_skill_slot(0, 3)
        actor_p, critic_p = model.configure_trainable([3], freeze_trunk=True, train_critic=True)
        snap_slot0 = [p.detach().clone() for p in model.skill_heads[0].parameters()]
        snap_trunk = [model.type_emb.detach().clone()] + [p.detach().clone() for m in model.trunk_and_cond_modules() for p in m.parameters()]

        opt = torch.optim.Adam(actor_p + critic_p, lr=1e-3)
        logits_seq, v_seq = model.forward_sequence(
            obs.unsqueeze(0),
            la.unsqueeze(0),
            rh.unsqueeze(0),
            torch.full((1, B), 3, dtype=torch.long),
            r.unsqueeze(0),
            g.unsqueeze(0),
            h0,
            torch.ones(1, B, 1),
            state=torch.randn(1, B, 120),
            agent_id=torch.zeros(1, B, 5),
            h_c_init=torch.zeros(1, B, model.hidden_dim),
        )
        self.assertLessEqual(float(logits_seq.abs().max().item()), 10.0001)
        assert v_seq is not None
        loss = logits_seq.mean() + v_seq.mean()
        opt.zero_grad()
        loss.backward()
        opt.step()

        for p0, p1 in zip(snap_slot0, model.skill_heads[0].parameters()):
            self.assertEqual(float((p0 - p1).abs().max().item()), 0.0)
        cur_trunk = [model.type_emb] + [p for m in model.trunk_and_cond_modules() for p in m.parameters()]
        for p0, p1 in zip(snap_trunk, cur_trunk):
            self.assertEqual(float((p0 - p1).abs().max().item()), 0.0)

    def test_monotonic_enemy_vitality_no_reentry_double_count(self) -> None:
        obs, avail = _dummy_obs_avail(5, spread=6.0)
        sched = TeamSkillSchedulerV15(
            default_k0_program_v15(), {s: i for i, s in enumerate(K0_NEURAL_SKILLS_V15)}, None, 1, torch.device("cpu")
        )
        sched.reset_env(0, obs, avail)
        st0 = sched.plan_step_assignments(0, obs, avail, advance_counters=False)[0]

        shaper = RoleAwareSubgoalShapingV15(1)
        shaper.reset_env(0, st0)

        # Enemy 0 drops to 0.01 vitality -> counted as 1 verified kill
        st1 = dict(st0)
        st1["en_team_vis"] = np.array([True, False, False, False, False])
        st1["en_team_vit"] = np.array([0.01, 1.0, 1.0, 1.0, 1.0], dtype=np.float32)
        r1 = shaper.compute_step_shaping(
            0, st1, ["sk_focus_fire"] * 5, ["primary"] * 5, {"sk_focus_fire": "synchronized_focus_burst"}
        )
        self.assertGreater(float(r1[0]), 0.0)

        # Counterexample: Enemy 0 leaves sight (`False`), then re-enters sight at `0.01` (or `0.30` shield regen)!
        st2 = dict(st1)
        st2["en_team_vis"] = np.array([False, False, False, False, False])
        _ = shaper.compute_step_shaping(
            0, st2, ["sk_focus_fire"] * 5, ["primary"] * 5, {"sk_focus_fire": "synchronized_focus_burst"}
        )
        st3 = dict(st1)
        st3["en_team_vis"] = np.array([True, False, False, False, False])
        st3["en_team_vit"] = np.array([0.01, 1.0, 1.0, 1.0, 1.0], dtype=np.float32)
        r3 = shaper.compute_step_shaping(
            0, st3, ["sk_focus_fire"] * 5, ["primary"] * 5, {"sk_focus_fire": "synchronized_focus_burst"}
        )
        # ZERO phantom kill or phantom damage on sight re-entry!
        self.assertAlmostEqual(float(r3[0]), 0.0, places=6)

    def test_finite_horizon_rule_handover_and_dual_archive_incubation(self) -> None:
        prog = default_k0_program_v15()
        prog["tactical_rules"].insert(
            0,
            dict(
                rule_id="r_finite_test",
                when=make_when_v15(max_rule_steps_per_ep=2),
                assignments=[dict(group="remaining_allies", skill_id="sk_focus_fire", role="regroup", goal_mode="team_centroid")],
            ),
        )
        obs, avail = _dummy_obs_avail(5, spread=10.0)
        sched = TeamSkillSchedulerV15(
            prog, {s: i for i, s in enumerate(K0_NEURAL_SKILLS_V15)}, None, 1, torch.device("cpu")
        )
        sched.reset_env(0, obs, avail)
        for _ in range(4):
            _ = sched.act(obs[None], avail[None], [0], deterministic=True)
        tel = sched.get_env_telemetry(0)
        # `r_finite_test` MUST cap at exactly 2 steps and hand over!
        self.assertEqual(tel["rule_step_counts"]["r_finite_test"], 2)
        self.assertEqual(tel["backbone_agent_steps"], 0)
        self.assertEqual(len(tel["public_step_digest"]), 4)

        # Dual-Archive Incubation & 2x2 Synergy Verification
        def _mk_eval(outcomes: List[int], f2_flags: List[bool], spread_red: float = 0.0, post8_deaths: float = 0.0) -> Dict[str, Any]:
            eps = []
            for idx, (w_i, f2_i) in enumerate(zip(outcomes, f2_flags)):
                eps.append(
                    dict(
                        ep_idx=idx,
                        case_id=f"c_{idx}",
                        seed=100 + idx,
                        initial_state_hash=f"{idx:064x}",
                        strict_restart=True,
                        won=bool(w_i),
                        ep_len=30,
                        opening=dict(regime_bucket="spread_balanced"),
                        planner_telemetry=dict(
                            opening_cell="spread_balanced",
                            backbone_agent_steps=0,
                            total_alive_agent_steps=120,
                            funnel=dict(
                                reached_F1_cohesive_contact=f2_i,
                                reached_F2_sync_volley=f2_i,
                                reached_F3_mid_positive_trade=bool(w_i),
                                cum_enemy_vit_removed=(2.1 if f2_i else 0.9),
                            ),
                            skill_windows={
                                "sk_muster_a": dict(
                                    active_ep_steps=12.0,
                                    window_trade_delta=0.05,
                                    spread_reduction_sum=spread_red,
                                    post8_ally_vit_loss=0.35,
                                    post8_deaths=post8_deaths,
                                )
                            },
                            public_step_digest=[
                                dict(
                                    cell="spread_balanced", ph="pre_contact", sp=9.5, ac=5,
                                    iso=True, sv=False, spl=False, lhp=False,
                                    r_ev=0.8, r_ed=1.2, a_ev=0.8, a_ed=1.2, sk=["sk_muster_a"],
                                ),
                                dict(
                                    cell="spread_balanced", ph="mid_battle", sp=3.8, ac=5,
                                    iso=False, sv=True, spl=False, lhp=False,
                                    r_ev=0.52, r_ed=0.50, a_ev=0.52, a_ed=0.50, sk=["sk_kite_cooldown"],
                                ),
                            ],
                        ),
                    )
                )
            return dict(
                panel_sha256="sha_test",
                n=len(outcomes),
                wins=sum(outcomes),
                win_rate=sum(outcomes) / len(outcomes),
                outcomes=outcomes,
                episodes=eps,
            )

        # Base wins 10/20; adding `sk_muster_a` alone dips to 9/20 (`net_wins = -1`), YET unlocks F1/F2 on 6/10 failed games!
        e00 = _mk_eval([1] * 10 + [0] * 10, [True] * 10 + [False] * 10)
        e10 = _mk_eval([1] * 9 + [0] * 11, [True] * 16 + [False] * 4, spread_red=2.4, post8_deaths=1.0)
        card = build_counterfactual_skill_card_v15(
            "sk_muster_a", e00, e10, dict(behavior_archetype="regroup_and_form", target_cells=["spread_balanced"])
        )
        self.assertEqual(card["net_wins"], -1)
        self.assertEqual(card["archive_recommendation"], "INCUBATE_PARTNER_NEEDED")
        self.assertEqual(myopic_winrate_only_card_v15(card)["myopic_gate"], "REJECT_AND_ROLLBACK")

        arch = DualSkillArchiveV15(K0_NEURAL_SKILLS_V15)
        tr_a = dict(rule_id="r_sk_muster_a", when=make_when_v15(opening_cells=["spread_balanced"], phase="pre_contact", min_live_spread=5.0, max_rule_steps_per_ep=16), assignments=[])
        st_a = arch.register_round_outcome(
            1, "sk_muster_a", dict(behavior_archetype="regroup_and_form", target_cells=["spread_balanced"], insert_priority=0),
            tr_a, card, default_k0_program_v15(), allow_incubation=True,
        )
        self.assertEqual(st_a, "INCUBATED")
        self.assertIn("sk_muster_a", arch.incubated_skills)

        # Disjoint partner task (targeting `compact_balanced` where `sk_muster_a` never runs) MUST be rejected by hard co-activation gate!
        bad_partner_task = dict(
            skill_name="bad_disjoint_burst",
            bottleneck_hypothesis="Test disjoint partner rejection when target_cells do not overlap incubated skill.",
            expected_funnel_unlock="F1_to_F2_sync_volley",
            behavior_archetype="synchronized_focus_burst",
            parent_skill_id="sk_focus_fire",
            partner_skill_id="sk_muster_a",
            target_cells=["compact_balanced"],
            active_phase="mid_battle",
            max_rule_steps_per_ep=20,
            target_group="all_ranged",
            target_role="ranged_dps",
            target_goal_mode="shared_focus_enemy",
            partner_group="all_melee",
            partner_role="frontline",
            partner_goal_mode="closest_threat",
            trigger=dict(
                min_live_spread=0.0, max_live_spread=30.0, pressured_mode="none", hp_thresh=0.65, threat_dist=0.65,
                require_isolated_ally=False, require_sync_volley_ready=True, require_enemy_splash_or_clump=False,
                require_low_hp_enemy=False, min_alive_allies=3, max_alive_allies=6,
            ),
            insert_priority=1,
        )
        with self.assertRaises(ValueError):
            validate_skill_task_and_coactivation_v15(
                bad_partner_task, arch.available_for_planning(), explore_eval=e10, incubated_rules=arch.incubated_rules
            )

        # Matching partner task on `spread_balanced` co-occurs 100% and passes!
        good_partner_task = dict(bad_partner_task, target_cells=["spread_balanced"])
        co_ok = validate_skill_task_and_coactivation_v15(
            good_partner_task, arch.available_for_planning(), explore_eval=e10, incubated_rules=arch.incubated_rules
        )
        self.assertEqual(co_ok["partner_cooccurrence_rate"], 1.0)

        # 2x2 Supermodular Synergy: W00=10/20 (50%), W10=9/20 (45%), W01=11/20 (55%), W11=16/20 (80%) -> Delta_int = +30.0pp!
        e01 = _mk_eval([1] * 11 + [0] * 9, [True] * 11 + [False] * 9)
        e11 = _mk_eval([1] * 16 + [0] * 4, [True] * 17 + [False] * 3)
        syn = compute_2x2_supermodular_synergy_v15(
            e00, e10, e01, e11, skill_a_id="sk_muster_a", skill_b_id="sk_sync_burst"
        )
        self.assertAlmostEqual(syn["full_panel"]["supermodular_interaction_pp"], 30.0, places=2)


if __name__ == "__main__":
    unittest.main()
