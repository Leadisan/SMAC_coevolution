"""Pure-CPU unit tests for BiCoSkill V6.2 (`context_dsl`, `coordinator_v62`, `team_trainer_v62`)."""
from __future__ import annotations

import tempfile
import unittest
from contextlib import contextmanager
from pathlib import Path
from typing import Any, Dict, List

import numpy as np
import torch
from jsonschema import Draft202012Validator

from paper_coev.coev_v41.networks_v41 import EntityTransformerV41ActorCritic
from paper_coev.coev_v5.protocol_v5 import FROZEN, sha
from paper_coev.coev_v61.contracts_v61 import (
    canonical_contract_cross_role_parallel,
    canonical_contract_opening_pre,
)
from paper_coev.coev_v62.context_dsl import (
    compute_four_category_overlap,
    context_plan_schema,
    default_when_predicate,
    extract_midbattle_precall_features,
    extract_opening_precall_features,
    matches_midbattle_predicate,
    matches_opening_predicate,
    statistical_context_selector,
)
from paper_coev.coev_v62.coordinator_v62 import ContextSkillCoordinatorV62, RegisteredSkillV62
from paper_coev.coev_v62.team_trainer_v62 import (
    TeamAwareSkillTrainEnvV62,
    scan_counterfactual_bank,
    train_functional_skill_ppo_v62,
)
from paper_coev.vec_env import get_obs_layout


def _make_obs(xy_list, hp_list, utype_list, enemy_vis=False, enemy_dist=0.45, race="protoss"):
    lay = get_obs_layout(race, 5)
    obs = np.zeros((5, lay["total"]), dtype=np.float32)
    en_s, ef = lay["enemy_start"], lay["enemy_feat"]
    own_s = lay["own_start"]
    for i in range(5):
        hp = float(hp_list[i])
        if hp <= 0:
            continue
        obs[i, own_s + 0] = hp
        obs[i, own_s + 1] = hp
        obs[i, own_s + 2] = float(xy_list[i][0]) / 32.0
        obs[i, own_s + 3] = float(xy_list[i][1]) / 32.0
        obs[i, own_s + 4 + int(utype_list[i])] = 1.0
        if enemy_vis:
            obs[i, en_s + 0] = 1.0
            obs[i, en_s + 1] = float(enemy_dist)
            obs[i, en_s + 2] = 0.2
            obs[i, en_s + 3] = 0.0
            obs[i, en_s + 4] = 0.8
            obs[i, en_s + 5] = 0.8
    return obs


class _MockConn:
    def __init__(self, wid: int, obs_dim: int, state_dim: int, n_actions: int):
        self.wid = wid
        self.obs_dim = obs_dim
        self.state_dim = state_dim
        self.n_actions = n_actions
        self.step_n = 0
        self.spec = None
        self._last_cmd = None
        self.ledger = None

    def send(self, msg):
        cmd, payload = msg
        self._last_cmd = cmd
        if cmd == "reset":
            self.step_n = 0
            self.spec = payload
        elif cmd == "step":
            self.step_n += 1
            if self.ledger is not None:
                self.ledger.record_step()

    def recv(self):
        # Spread balanced opening (melee=1, ranged=4), enemies appear at step 3, episode ends at step 6
        spread_xy = [(4.0, 4.0), (5.0, 26.0), (8.0, 14.0), (9.0, 18.0), (10.0, 8.0)]
        # Move closer each step
        xy = [(x + 0.4 * self.step_n, y + (16.0 - y) * 0.08 * self.step_n) for (x, y) in spread_xy]
        hp = [0.85, 0.55 if self.step_n >= 3 else 0.90, 0.85, 0.85, 0.85]
        ut = [1, 0, 0, 0, 2]
        o = _make_obs(xy, hp, ut, enemy_vis=(self.step_n >= 3), enemy_dist=0.40)
        s = np.zeros(self.state_dim, dtype=np.float32)
        a = np.ones((5, self.n_actions), dtype=np.float32)
        if self._last_cmd == "reset":
            return o, s, a, {}
        done = self.step_n >= 6
        won = bool(done and (self.wid % 2 == 0))
        return o, s, a, (1.0 if won else 0.1), done, {"battle_won": won}


class _MockLedgerEnv:
    def __init__(self, n_envs: int = 4):
        lay = get_obs_layout("protoss", 5)
        self.n_envs = n_envs
        self.n_agents = 5
        self.n_actions = 11
        self.obs_shape = lay["total"]
        self.state_shape = 98
        self._cur_col = None
        self._counts = {c: 0 for c in ("demo", "skill_train", "pre_option", "combat", "dev_eval", "test_eval")}
        self.parents = [_MockConn(i, self.obs_shape, self.state_shape, self.n_actions) for i in range(n_envs)]
        for p in self.parents:
            p.ledger = self

    def record_step(self):
        assert self._cur_col is not None, "step outside ledger column!"
        self._counts[self._cur_col] += 1

    @contextmanager
    def column(self, name: str):
        prev = self._cur_col
        self._cur_col = name
        try:
            yield
        finally:
            self._cur_col = prev

    def counts(self) -> Dict[str, int]:
        return dict(self._counts)


class TestV62CPU(unittest.TestCase):
    def test_01_frozen_checksums_intact(self):
        for f, h in FROZEN.items():
            self.assertEqual(sha(f), h, f"Frozen file drifted: {f}")

    def test_02_precall_features_and_schema_validation(self):
        xy = [(4.0, 4.0), (6.0, 26.0), (10.0, 14.0), (11.0, 16.0), (11.5, 18.0)]
        obs0 = _make_obs(xy, [1.0] * 5, [1, 0, 0, 0, 2], enemy_vis=False)
        av0 = np.ones((5, 11), dtype=np.float32)
        f0 = extract_opening_precall_features(obs0, av0, race="protoss")
        self.assertEqual(f0["cell"], "spread_balanced")
        self.assertEqual(f0["melee_count"], 1)
        self.assertEqual(f0["rare_count"], 1)
        self.assertFalse(f0["enemy_visible_t0"])
        self.assertAlmostEqual(f0["midline_margin_t0"], 4.5, places=2)
        self.assertGreater(f0["max_isolated_dist_t0"], 8.0)

        w_ok = {**default_when_predicate(["spread_balanced"]), "min_spread": 18.0, "min_midline_margin": 4.0, "require_no_enemy_t0": True}
        self.assertTrue(matches_opening_predicate(w_ok, f0))
        w_no = {**w_ok, "min_midline_margin": 6.0}
        self.assertFalse(matches_opening_predicate(w_no, f0))

        ft = extract_midbattle_precall_features(obs0, primary_id=2, step_idx=12, race="protoss")
        self.assertEqual(ft["n_alive_allies"], 5)
        self.assertGreater(ft["nearest_melee_dist_to_primary"], 10.0)
        self.assertFalse(matches_midbattle_predicate({"max_melee_to_primary_dist": 8.0}, ft))
        self.assertTrue(matches_midbattle_predicate({"max_melee_to_primary_dist": 15.0}, ft))

        # Validate ContextPlan JSON Schema
        sch = context_plan_schema(["p1_xrole", "r2_rally"])
        plan = dict(
            plan_name="test_context_plan",
            rationale="Use rally when spread & margin >= 4, and AB when melee nearby.",
            rules=[
                dict(rule_id="r_rally", skill_id="r2_rally", support_mode="none", reset_successor_gru=False, when=w_ok),
                dict(rule_id="r_ab", skill_id="p1_xrole", support_mode="nearest_melee", reset_successor_gru=False, when=default_when_predicate(["spread_balanced"])),
            ],
        )
        Draft202012Validator(sch).validate(plan)

    def test_03_nested_multiskill_identity_handover_exact(self):
        """Identical-weight `opening_pre -> cross_role_parallel -> backbone` MUST be 100% byte-identical to bare backbone!"""
        torch.manual_seed(42)
        lay = get_obs_layout("protoss", 5)
        bb = EntityTransformerV41ActorCritic(lay["total"], 98, 11, 5, race="protoss").eval()

        c_pre = canonical_contract_opening_pre(target_scope="spread_balanced")
        c_pre["skill_name"] = "rally_id"
        c_pre["handover"]["reset_successor_gru"] = False
        c_xr = canonical_contract_cross_role_parallel(target_scope="spread_balanced", support_mode="nearest_melee")
        c_xr["skill_name"] = "xrole_id"
        c_xr["handover"]["reset_successor_gru"] = False

        reg = {
            "rally_id": RegisteredSkillV62("rally_id", c_pre, bb, None),
            "xrole_id": RegisteredSkillV62("xrole_id", c_xr, bb, bb),
        }
        rules = [
            dict(rule_id="r1", skill_id="rally_id", support_mode="none", reset_successor_gru=False, when=default_when_predicate(["spread_balanced"])),
            dict(rule_id="r2", skill_id="xrole_id", support_mode="nearest_melee", reset_successor_gru=False, when=default_when_predicate(["spread_balanced"])),
        ]

        c_bare = ContextSkillCoordinatorV62(bb, {}, [], n_envs=1, device=torch.device("cpu"))
        c_nest = ContextSkillCoordinatorV62(bb, reg, rules, n_envs=1, device=torch.device("cpu"))

        av = np.ones((5, 11), dtype=np.float32)
        seq = [
            _make_obs([(4, 4), (5, 26), (8, 14), (9, 18), (10, 8)], [1.0] * 5, [1, 0, 0, 0, 2], enemy_vis=False),
            _make_obs([(5, 6), (6, 24), (9, 14), (10, 17), (10, 9)], [1.0] * 5, [1, 0, 0, 0, 2], enemy_vis=False),
            _make_obs([(6, 8), (7, 22), (10, 14), (11, 16), (11, 10)], [0.9, 0.9, 0.9, 0.9, 0.9], [1, 0, 0, 0, 2], enemy_vis=True, enemy_dist=0.5),
            _make_obs([(7, 10), (8, 20), (11, 14), (12, 15), (12, 11)], [0.9, 0.5, 0.8, 0.8, 0.8], [1, 0, 0, 0, 2], enemy_vis=True, enemy_dist=0.4),
            _make_obs([(8, 11), (9, 18), (11, 14), (12, 15), (12, 11)], [0.8, 0.45, 0.8, 0.7, 0.8], [1, 0, 0, 0, 2], enemy_vis=True, enemy_dist=0.4),
        ]
        c_bare.reset_env(0, obs=seq[0], avail=av)
        c_nest.reset_env(0, obs=seq[0], avail=av)
        for t, o in enumerate(seq):
            a_b = c_bare.act_batch([o], [av], deterministic=True)[0]
            a_n = c_nest.act_batch([o], [av], deterministic=True)[0]
            self.assertEqual(a_b, a_n, f"Action diverged at step {t}: bare={a_b} vs nested={a_n}")
            nxt = seq[min(t + 1, len(seq) - 1)]
            done = t == len(seq) - 1
            c_bare.observe_after_step(0, nxt, done)
            c_nest.observe_after_step(0, nxt, done)

        t_bare = c_bare.get_telemetry(0)
        t_nest = c_nest.get_telemetry(0)
        self.assertEqual(t_bare["actions_sha256"], t_nest["actions_sha256"])
        # Confirm BOTH rally_id (step 0 -> early_contact step 2) AND xrole_id (step 3) actually triggered!
        fired = [e["slot_id"] for e in t_nest["skill_events"]]
        self.assertEqual(fired, ["rally_id", "xrole_id"])

    def test_04_team_trainer_bank_phase1_to_phase2_and_zero_dead_slots(self):
        torch.manual_seed(7)
        lay = get_obs_layout("protoss", 5)
        bb = EntityTransformerV41ActorCritic(lay["total"], 98, 11, 5, race="protoss").eval()
        c_xr = canonical_contract_cross_role_parallel(target_scope="spread_balanced", support_mode="nearest_melee")
        c_xr["skill_name"] = "p1_xrole"
        reg = {"p1_xrole": RegisteredSkillV62("p1_xrole", c_xr, bb, bb)}
        rules = [dict(rule_id="r_ab", skill_id="p1_xrole", support_mode="nearest_melee", reset_successor_gru=False, when=default_when_predicate(["spread_balanced"]))]

        c_pre = canonical_contract_opening_pre(target_scope="spread_balanced")
        c_pre["skill_name"] = "r2_rally"
        c_pre["handover"]["reset_successor_gru"] = False

        with tempfile.TemporaryDirectory() as td:
            ckpt = Path(td) / "bb.pt"
            bb.save(ckpt)
            vec = _MockLedgerEnv(n_envs=4)
            bank = scan_counterfactual_bank(
                vec, bb, reg, rules, "spread_balanced", bank_size=8, seed=101, device=torch.device("cpu")
            )
            self.assertEqual(bank["bank_size"], 8)
            self.assertGreater(bank["steps_scanned"], 0)
            self.assertGreater(bank["n_fail"], 0)
            self.assertGreater(bank["n_win"], 0)

            env = TeamAwareSkillTrainEnvV62(
                vec,
                bb,
                c_pre,
                successor_registry=reg,
                successor_rules=rules,
                counterfactual_bank=bank,
                delta_v_weight=1.0,
                device=torch.device("cpu"),
                seed=202,
            )
            res = train_functional_skill_ppo_v62(
                env,
                ckpt,
                Path(td) / "out",
                "v62_mock",
                total_skill_steps=64,
                local_warmup_native_steps=16,
                rollout_len=4,
                ppo_epochs=1,
                num_mini_batch=2,
                warmup_critic_updates=1,
                seed=303,
                device=torch.device("cpu"),
            )
            self.assertEqual(res["audit"]["dead_slots_in_train_mask"], 0)
            self.assertGreater(res["audit"]["post_handover_steps"], 0)
            self.assertEqual(vec.counts()["skill_train"], res["audit"]["active_skill_steps"])

    def test_05_four_category_overlap_and_statistical_selector(self):
        def _mk_eval(outcomes: List[int]) -> Dict[str, Any]:
            eps = []
            for i, w in enumerate(outcomes):
                cell = "spread_balanced" if i < 12 else "compact_balanced"
                sp = 22.0 if i < 6 else (15.0 if i < 12 else 2.5)
                eps.append(
                    dict(
                        ep_idx=i,
                        won=bool(w),
                        ep_return=16.0 if w else 13.0,
                        opening_regime=dict(spawn_layout=("spread" if i < 12 else "compact"), melee_count=1, rare_count=0, max_ally_spread=sp),
                        bd=dict(engage_spread=0.45),
                        diag=dict(first_death_step=18, multi_drop_steps=1),
                        planner_telemetry=dict(
                            opening_precall_features=dict(
                                cell=cell, max_ally_spread=sp, max_isolated_dist_t0=8.0 if i < 6 else 2.0,
                                midline_margin_t0=5.0 if i < 6 else 1.0, melee_count=1, rare_count=0, enemy_visible_t0=False,
                            )
                        ),
                    )
                )
            return dict(n=len(outcomes), wins=sum(outcomes), outcomes=outcomes, episodes=eps)

        # Episodes 0..5 (spread>=18): AB loses 4, Rally wins ALL 6! Episodes 6..11 (spread=15): AB wins 5, Rally loses 3!
        ev_bb = _mk_eval([0, 0, 0, 0, 1, 1,  1, 1, 1, 1, 1, 0,  1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 0, 0])
        ev_ab = _mk_eval([0, 0, 0, 0, 1, 1,  1, 1, 1, 1, 1, 0,  1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 0, 0])
        ev_rl = _mk_eval([1, 1, 1, 1, 1, 1,  0, 0, 0, 1, 1, 0,  1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 0, 0])

        ov = compute_four_category_overlap({"BB": ev_bb, "AB": ev_ab, "RALLY": ev_rl}, newest_key="RALLY")
        self.assertEqual(ov["counts"]["new_only_solve"], 4)
        self.assertEqual(ov["counts"]["common_fail"], 3)

        tmpl = dict(rule_id="t", skill_id="r2_rally", support_mode="none", reset_successor_gru=False, when=default_when_predicate(["spread_balanced"]))
        sel = statistical_context_selector(ev_ab, {"RALLY": (ev_rl, tmpl)}, min_bucket_n=6, shrinkage_prior=2.0, min_shrunk_net=0.1)
        # Must select spread >= 18 / margin >= 4 predicate (net +4/6) and NOT all_in_cell (net +1/12)!
        self.assertEqual(len(sel["rules"]), 1)
        r0 = sel["rules"][0]
        self.assertIn("spread_balanced", r0["when"]["cells"])
        self.assertTrue(r0["when"]["min_spread"] >= 18.0 or r0["when"]["min_midline_margin"] >= 4.0 or r0["when"]["min_isolated_dist"] >= 6.0)

    def test_06_evaluate_panel_runner_interface_matches_v61_byte_exact(self):
        """Verify `reset_envs -> act -> on_terminal -> get_env_telemetry` matches V6.1 `FunctionalSkillCoordinatorV61`."""
        from paper_coev.coev_v61.executor_v61 import FunctionalSkillCoordinatorV61, SkillSlotV61
        from paper_coev.coev_v62.run_v62_coev import ScopedGeneralRunner

        torch.manual_seed(11)
        lay = get_obs_layout("protoss", 5)
        bb = EntityTransformerV41ActorCritic(lay["total"], 98, 11, 5, race="protoss").eval()
        p_mod = EntityTransformerV41ActorCritic(lay["total"], 98, 11, 5, race="protoss").eval()
        s_mod = EntityTransformerV41ActorCritic(lay["total"], 98, 11, 5, race="protoss").eval()
        c_xr = canonical_contract_cross_role_parallel(target_scope="balanced", support_mode="nearest_melee")
        c_xr["skill_name"] = "p1_xrole"

        v61 = FunctionalSkillCoordinatorV61(
            bb,
            [SkillSlotV61("p1_xrole", c_xr, p_mod, ["balanced"], support_model=s_mod, override_support_mode="nearest_melee")],
            n_envs=1,
            device=torch.device("cpu"),
            race="protoss",
            history_mode="inherit",
        )
        v62 = ContextSkillCoordinatorV62(
            bb,
            {"p1_xrole": RegisteredSkillV62("p1_xrole", c_xr, p_mod, s_mod)},
            [dict(rule_id="r_ab", skill_id="p1_xrole", support_mode="nearest_melee", reset_successor_gru=False, when=default_when_predicate(["compact_balanced", "spread_balanced"]))],
            n_envs=1,
            device=torch.device("cpu"),
            race="protoss",
            history_mode="inherit",
        )
        scoped = ScopedGeneralRunner(bb, p_mod, ["compact_balanced", "spread_balanced"], n_envs=1, device=torch.device("cpu"))

        av = np.ones((1, 5, 11), dtype=np.float32)
        seq = [
            _make_obs([(4, 4), (5, 26), (8, 14), (9, 18), (10, 8)], [1.0] * 5, [1, 0, 0, 0, 2], enemy_vis=False)[None],
            _make_obs([(6, 8), (7, 22), (10, 14), (11, 16), (11, 10)], [0.9, 0.5, 0.9, 0.9, 0.9], [1, 0, 0, 0, 2], enemy_vis=True, enemy_dist=0.4)[None],
            _make_obs([(7, 10), (8, 20), (11, 14), (12, 15), (12, 11)], [0.85, 0.45, 0.85, 0.85, 0.85], [1, 0, 0, 0, 2], enemy_vis=True, enemy_dist=0.4)[None],
        ]
        for r in (v61, v62, scoped):
            r.reset_envs([0], seq[0], av)
        for o in seq:
            a1 = v61.act(o, av, [0], deterministic=True)
            a2 = v62.act(o, av, [0], deterministic=True)
            a3 = scoped.act(o, av, [0], deterministic=True)
            np.testing.assert_array_equal(a1, a2)
            self.assertEqual(a3.shape, (1, 5))
        for r in (v61, v62, scoped):
            r.on_terminal(0, seq[-1][0], av[0])
        t1 = v61.get_env_telemetry(0)
        t2 = v62.get_env_telemetry(0)
        t3 = scoped.get_env_telemetry(0)
        self.assertEqual(t1["actions_sha256"], t2["actions_sha256"])
        self.assertTrue(t2["any_skill_triggered"])
        self.assertTrue(t3["used_gen_model"])
        self.assertEqual(len(t3["actions_sha256"]), 16)


if __name__ == "__main__":
    unittest.main()
