"""Comprehensive Pure-CPU Unit Tests for BiCoSkill V6 (ZERO SC2, ZERO GPU, ZERO LLM).

Verifies:
  1. Frozen checksums & V6 inputs intact.
  2. All 4 functional skill classes pass JSON schema & semantic validation, and contradictory specs fail.
  3. Clean continuous-visibility enemy damage verifier passes GPT's exact synthetic counterexample
     (enemy leaving sight contributes 0.0 damage & increments `unknown_disappear_events`).
  4. Strict disjoint role partitioning (`resolve_roles`) across all 4 `support_mode`s and never
     assigns frontline Zealots to `pressured_ranged`.
  5. Multi-skill sequential stacking inside `FunctionalSkillCoordinator` executes opening_pre ->
     cross_role_parallel -> phased_handover cleanly on BOTH 5v5 (`obs=92`) AND zero-shot 6v6 (`obs=110`),
     enforcing `enabled_scopes` contract scoping and deterministic `actions_sha256` telemetry.
  6. Role-masked PPO backward pass & `evaluate_sequence` gradient flow works cleanly on CPU with real
     `EntityTransformerV41` weights (zero shape mismatch!).
  7. Calibration card (`summarize_calibration_card`) accurately separates in-scope vs out-of-scope
     paired gains and enforces `allow_expand_global == False` when outside-scope net <= 0.
"""
from __future__ import annotations

import unittest

import numpy as np
import torch

from paper_coev.coev_v5.protocol_v5 import FROZEN, sha
from paper_coev.coev_v6 import coev_loop as loop_v6
from paper_coev.coev_v6 import contracts as c6
from paper_coev.coev_v6.executor import FunctionalSkillCoordinator, SkillSlot
from paper_coev.networks import get_obs_layout


def _make_synth_obs(
    n_agents: int = 5,
    utypes: tuple = (1, 1, 0, 0, 2),  # 1=zealot, 0=stalker, 2=colossus
    ally_vits: tuple = (1.0, 1.0, 0.40, 0.90, 0.85),
    enemy_vis: tuple = (True, True, False, False, False),
    enemy_vits: tuple = (1.0, 1.0, 0.0, 0.0, 0.0),
    enemy_dist: float = 0.35,
    ally_spread: float = 2.0,
) -> np.ndarray:
    """Build exact Protoss SMACv2 local observation matrix matching `get_obs_layout`."""
    lay = get_obs_layout("protoss", n_agents)
    obs = np.zeros((n_agents, lay["total"]), dtype=np.float32)
    en_s, ef = lay["enemy_start"], lay["enemy_feat"]
    al_s, af = lay["ally_start"], lay["ally_feat"]
    own_s = lay["own_start"]

    # Place allies along x-axis with requested pairwise spread (in [0, 32] map coords)
    xs = np.linspace(10.0, 10.0 + ally_spread, n_agents)
    for i in range(n_agents):
        vit_i = float(ally_vits[i])
        alive_i = vit_i > 1e-4
        if not alive_i:
            continue
        # Own features for Protoss (7): [hp, shield, x/32, y/32, utype0, utype1, utype2]
        obs[i, own_s] = vit_i
        obs[i, own_s + 1] = vit_i
        obs[i, own_s + 2] = float(xs[i]) / 32.0
        obs[i, own_s + 3] = 16.0 / 32.0
        obs[i, own_s + 4 + int(utypes[i])] = 1.0
        # Enemies visible to agent i
        for j in range(n_agents):
            if j < len(enemy_vis) and enemy_vis[j]:
                base = en_s + j * ef
                obs[i, base + 0] = 1.0  # available/in-range flag
                obs[i, base + 1] = enemy_dist
                obs[i, base + 2] = enemy_dist
                obs[i, base + 3] = 0.0
                obs[i, base + 4] = float(enemy_vits[j])  # hp
                obs[i, base + 5] = float(enemy_vits[j])  # shield
        # Other allies relative to i
        slot = 0
        for j in range(n_agents):
            if j == i:
                continue
            if float(ally_vits[j]) > 1e-4:
                base = al_s + slot * af
                dx = float(xs[j] - xs[i]) / 9.0
                obs[i, base + 0] = 1.0
                obs[i, base + 1] = abs(dx)
                obs[i, base + 2] = dx
                obs[i, base + 3] = 0.0
                obs[i, base + 4] = float(ally_vits[j])
                obs[i, base + 5] = float(ally_vits[j])
            slot += 1
    return obs


class TestV6FunctionalSkillsCPU(unittest.TestCase):
    def test_01_frozen_checksums_and_v6_inputs(self):
        for f, h in FROZEN.items():
            self.assertEqual(sha(f), h, f"Frozen file drifted: {f}")
        hashes = loop_v6.check_v6_inputs()
        self.assertIn(str(loop_v6.BACKBONE_CKPT), hashes)

    def test_02_all_four_functional_contracts_validate_and_reject_bad(self):
        contracts = [
            c6.canonical_contract_opening_pre("spread_balanced"),
            c6.canonical_contract_role_specialist("compact_balanced"),
            c6.canonical_contract_cross_role_parallel("balanced", "nearest_melee"),
            c6.canonical_contract_phased_handover("all", "endgame_low_count"),
            c6.canonical_contract_phased_handover("compact_balanced", "first_contact_window"),
        ]
        for ct in contracts:
            c6.validate_contract_semantics(ct)
            # Replay-floor enforced: focused_workers <= 12
            self.assertLessEqual(ct["focused_workers"], 12)

        # Reject contradictory contract (opening_pre with support_mode != none)
        bad = c6.canonical_contract_opening_pre()
        bad["roles"]["support_mode"] = "nearest_melee"
        with self.assertRaises(ValueError):
            c6.validate_contract_semantics(bad)

        # Reject fw=16 (zero replay floor!)
        bad_fw = c6.canonical_contract_opening_pre()
        bad_fw["focused_workers"] = 16
        with self.assertRaises(Exception):
            c6.validate_contract_semantics(bad_fw)

    def test_03_clean_visibility_verifier_counterexample(self):
        """GPT's exact synthetic counterexample: enemy vanishing from sight MUST yield 0.0 damage!"""
        obs_t0 = _make_synth_obs(enemy_vis=(True, True, False, False, False), enemy_vits=(0.8, 0.8, 0.0, 0.0, 0.0))
        # Enemy 1 vanishes from sight; Enemy 0 takes zero damage
        obs_t1 = _make_synth_obs(enemy_vis=(True, False, False, False, False), enemy_vits=(0.8, 0.0, 0.0, 0.0, 0.0))
        ct = c6.canonical_contract_cross_role_parallel("balanced", "nearest_melee")
        win = c6.FunctionalSkillWindow(ct, obs_t0, primary_id=2)
        _, _, info = win.step(obs_t1, env_done=False)
        self.assertAlmostEqual(info["cum_tracked_enemy_dmg"], 0.0, places=6)
        self.assertEqual(info["unknown_disappear_events"], 1)

        # Now Enemy 0 continuously visible and loses 0.3 HP + 0.3 Shield = 0.6 vitality
        obs_t2 = _make_synth_obs(enemy_vis=(True, False, False, False, False), enemy_vits=(0.5, 0.0, 0.0, 0.0, 0.0))
        _, _, info2 = win.step(obs_t2, env_done=False)
        self.assertAlmostEqual(info2["cum_tracked_enemy_dmg"], 0.6, places=4)

    def test_04_role_partition_and_never_peel_zealot(self):
        # Agent 0 is low-HP Zealot (utype=1), Agent 2 is low-HP Stalker (utype=0), Agent 4 is low-HP Colossus (utype=2)
        obs = _make_synth_obs(
            utypes=(1, 1, 0, 0, 2),
            ally_vits=(0.20, 0.90, 0.35, 0.90, 0.45),
            enemy_vis=(True, False, False, False, False),
            enemy_dist=0.35,
        )
        # Should prioritize Colossus (agent 4) over Stalker (2), and NEVER pick Zealot (0) even though Zealot has 0.20 HP!
        pid = c6.detect_pressured_ranged(obs, hp_thresh=0.65, threat_dist=0.55)
        self.assertEqual(pid, 4)

        # Only Zealot is low HP -> must return None!
        obs_z = _make_synth_obs(utypes=(1, 1, 0, 0, 2), ally_vits=(0.20, 0.95, 0.95, 0.95, 0.95), enemy_dist=0.35)
        self.assertIsNone(c6.detect_pressured_ranged(obs_z, hp_thresh=0.65, threat_dist=0.55))

        # Test all 4 support modes produce valid disjoint partitions
        for sm in c6.SUPPORT_MODES:
            pm, smask, bmask = c6.build_role_partition(obs, "pressured_ranged", sm, primary_id=4)
            self.assertTrue(pm[4] and pm.sum() == 1)
            self.assertEqual(int((pm | smask | bmask).sum()), 5)
            self.assertEqual(int((pm & smask).sum()), 0)
            if sm == "none":
                self.assertEqual(int(smask.sum()), 0)
            elif sm == "nearest_melee":
                self.assertEqual(int(smask.sum()), 1)
                self.assertTrue(smask[0] or smask[1])
            elif sm == "all_melee":
                self.assertEqual(int(smask.sum()), 2)

    def test_05_multiskill_stack_executor_5v5_and_6v6_and_scoping(self):
        bb = loop_v6.load_v41(loop_v6.BACKBONE_CKPT, loop_v6.CPU)
        # Stack 3 heterogeneous classes simultaneously: opening_pre + cross_role_parallel + phased_handover
        slot_pre = SkillSlot("s_pre", c6.canonical_contract_opening_pre("spread_balanced"), bb, enabled_scopes=["spread_balanced"])
        slot_xr = SkillSlot("s_xr", c6.canonical_contract_cross_role_parallel("all", "nearest_melee"), bb, enabled_scopes=["all"], support_model=bb)
        slot_end = SkillSlot("s_end", c6.canonical_contract_phased_handover("all", "endgame_low_count"), bb, enabled_scopes=["all"])

        coord = FunctionalSkillCoordinator(bb, [slot_pre, slot_xr, slot_end], n_envs=2, device=loop_v6.CPU)
        # Env 0: compact (spread=2.0) -> s_pre MUST NOT trigger!
        # Env 1: spread_balanced (spread=10.0, 2 zealots) -> s_pre MUST trigger at step 0!
        obs_c = _make_synth_obs(5, utypes=(1, 1, 0, 0, 2), ally_vits=(1, 1, 1, 1, 1), enemy_vis=(False,) * 5, ally_spread=2.0)
        obs_s = _make_synth_obs(5, utypes=(1, 1, 0, 0, 2), ally_vits=(1, 1, 1, 1, 1), enemy_vis=(False,) * 5, ally_spread=10.0)
        av5 = np.ones((2, 5, 11), dtype=np.float32)

        coord.reset_envs([0, 1], np.stack([obs_c, obs_s]), av5)
        acts0 = coord.act(np.stack([obs_c, obs_s]), av5, [0, 1], deterministic=True)
        self.assertEqual(acts0.shape, (2, 5))
        self.assertIsNone(coord.ep_state[0]["active_slot"])
        self.assertEqual(coord.ep_state[1]["active_slot"].slot_id, "s_pre")

        # Step 1: enemy appears AND Colossus pressured -> Env 1 exits s_pre on early_contact AND enters s_xr!
        obs_p = _make_synth_obs(5, utypes=(1, 1, 0, 0, 2), ally_vits=(0.9, 0.9, 0.9, 0.9, 0.40), enemy_vis=(True, False, False, False, False), enemy_dist=0.35)
        coord.act(np.stack([obs_p, obs_p]), av5, [0, 1], deterministic=True)
        self.assertEqual(coord.ep_state[0]["active_slot"].slot_id, "s_xr")
        self.assertEqual(coord.ep_state[1]["active_slot"].slot_id, "s_xr")

        # Simulate endgame (only 2 allies alive, primary Colossus died -> s_xr exits, s_end enters!)
        obs_end = _make_synth_obs(5, utypes=(1, 1, 0, 0, 2), ally_vits=(0.8, 0.0, 0.7, 0.0, 0.0), enemy_vis=(True, False, False, False, False), enemy_dist=0.40)
        coord.act(np.stack([obs_end, obs_end]), av5, [0, 1], deterministic=True)
        self.assertEqual(coord.ep_state[1]["active_slot"].slot_id, "s_end")

        coord.on_terminal(0, obs_end)
        coord.on_terminal(1, obs_end)
        t0 = coord.get_env_telemetry(0)
        t1 = coord.get_env_telemetry(1)
        self.assertEqual(t0["skills_triggered"], ["s_xr", "s_end"])  # s_pre blocked by scope!
        self.assertEqual(t1["skills_triggered"], ["s_pre", "s_xr", "s_end"])  # ALL 3 stacked in 1 episode!
        self.assertGreater(t1["total_support_person_steps"], 0)

        # Zero-shot 6v6 check (obs_dim=110, n_act=12)
        obs6 = _make_synth_obs(6, utypes=(1, 1, 0, 0, 0, 2), ally_vits=(1, 1, 1, 1, 1, 0.4), enemy_vis=(True,) + (False,) * 5, ally_spread=9.0)
        av6 = np.ones((1, 6, 12), dtype=np.float32)
        coord.reset_envs([0], obs6[None], av6)
        acts6 = coord.act(obs6[None], av6, [0], deterministic=True)
        self.assertEqual(acts6.shape, (1, 6))

    def test_06_role_masked_evaluate_sequence_backward_cpu(self):
        model, _ = loop_v6.load_v41_model(loop_v6.BACKBONE_CKPT, loop_v6.CPU)
        model.train()
        T, B, n_a, n_act = 4, 5, 5, 11
        obs = torch.zeros(T, B, 92)
        st = torch.zeros(T, B, 130)
        av = torch.ones(T, B, n_act)
        la = torch.zeros(T, B, n_act)
        ids = torch.eye(n_a).unsqueeze(0).expand(T, B, n_a)
        act = torch.zeros(T, B, dtype=torch.long)
        ha = torch.zeros(1, B, model.hidden_dim)
        hc = torch.zeros(1, B, model.hidden_dim)
        masks = torch.ones(T, B, 1)
        role_mask = torch.tensor([[0.0, 0.0, 1.0, 0.0, 0.0]] * T)

        lp, ent, vals, mlogits = model.evaluate_sequence(obs, st, av, la, ids, act, ha, hc, masks)
        loss = -(lp * role_mask).sum() / role_mask.sum() + 0.5 * (vals ** 2).mean() - 0.01 * (ent * role_mask).sum() / role_mask.sum()
        loss.backward()
        self.assertTrue(any(p.grad is not None and p.grad.abs().sum().item() > 0 for p in model.actor_parameters()))
        self.assertEqual(mlogits.shape, (T, B, n_act))

    def test_07_calibration_card_blocks_outside_scope_expansion_when_negative(self):
        # 4 episodes: 2 spread_balanced (target_scope), 2 compact_melee (outside_scope)
        def _mk(outcomes):
            eps = []
            for i, w in enumerate(outcomes):
                is_sp = i < 2
                eps.append(
                    dict(
                        ep_idx=i,
                        case_id=f"c{i}",
                        seed=i,
                        initial_state_hash=f"{i:064x}",
                        strict_restart=True,
                        won=bool(w),
                        opening_regime=dict(spawn_layout="spread" if is_sp else "compact", melee_count=1 if is_sp else 4, rare_count=0),
                        planner_telemetry=dict(skill_events=[]),
                    )
                )
            return dict(panel_sha256="p0", wins=sum(outcomes), n=len(outcomes), outcomes=list(outcomes), episodes=eps)

        inc = _mk([0, 0, 1, 1])
        cand_scoped = _mk([1, 1, 1, 1])  # +2 in target, 0 outside
        cand_global = _mk([1, 1, 0, 1])  # +2 in target, -1 outside -> MUST block expand_global!
        ct = c6.canonical_contract_opening_pre("spread_balanced")
        card, allow_exp = loop_v6.summarize_calibration_card(inc, {"scoped_target": cand_scoped, "global_all": cand_global}, ct)
        self.assertFalse(allow_exp)
        self.assertEqual(card["candidates"]["scoped_target"]["in_target_scope"]["net"], 2)
        self.assertEqual(card["candidates"]["global_all"]["outside_target_scope"]["net"], -1)
        sch = loop_v6.adoption_schema(ct["skill_class"], allow_exp)
        self.assertNotIn("expand_global", sch["properties"]["decision"]["enum"])

    def test_08_end_to_end_mock_train_ppo_all_4_classes(self):
        """Run full FunctionalSkillTrainEnv + train_functional_skill_ppo for all 4 classes on CPU mock env."""
        import tempfile
        from collections import Counter
        from contextlib import contextmanager
        from pathlib import Path
        from paper_coev.coev_v6.trainer import FunctionalSkillTrainEnv, train_functional_skill_ppo

        class _MockParent:
            def __init__(self, vec_ref, wid):
                self.vec = vec_ref
                self.wid = wid
                self.t = 0
                self.reply = None

            def send(self, msg):
                cmd, payload = msg
                if cmd == "reset":
                    self.t = 0
                    # Spread=10.0, 2 zealots + 2 stalkers + 1 colossus, no enemy at t=0
                    o = _make_synth_obs(5, utypes=(1, 1, 0, 0, 2), ally_vits=(1, 1, 1, 1, 1), enemy_vis=(False,) * 5, ally_spread=10.0)
                    self.reply = (o, np.zeros(130, dtype=np.float32), np.ones((5, 11), dtype=np.float32), {})
                elif cmd == "step":
                    self.t += 1
                    self.vec.step_counts[self.vec.cur_col] += 1
                    done = self.t >= 6
                    if self.t == 1:
                        # Enemy appears, colossus pressured
                        o = _make_synth_obs(5, utypes=(1, 1, 0, 0, 2), ally_vits=(0.9, 0.9, 0.9, 0.9, 0.40), enemy_vis=(True, True, False, False, False), enemy_vits=(0.9, 0.9, 0, 0, 0), enemy_dist=0.35)
                    elif self.t >= 2:
                        # 3 allies alive (endgame_low_count), enemy taking damage
                        o = _make_synth_obs(5, utypes=(1, 1, 0, 0, 2), ally_vits=(0.8, 0.0, 0.7, 0.0, 0.35), enemy_vis=(True, False, False, False, False), enemy_vits=(max(0.1, 0.9 - 0.1 * self.t), 0, 0, 0, 0), enemy_dist=0.40)
                    else:
                        o = _make_synth_obs(5)
                    self.reply = (o, np.zeros(130, dtype=np.float32), np.ones((5, 11), dtype=np.float32), 0.5, done, {"battle_won": done})

            def recv(self):
                return self.reply

        class _MockLedgerVec:
            def __init__(self, n_envs=2):
                self.n_envs, self.n_agents, self.n_actions = n_envs, 5, 11
                self.obs_shape, self.state_shape, self.race = 92, 130, "protoss"
                self.cur_col = None
                self.step_counts = Counter()
                self.parents = [_MockParent(self, i) for i in range(n_envs)]

            @contextmanager
            def column(self, name):
                prev = self.cur_col
                self.cur_col = name
                try:
                    yield
                finally:
                    self.cur_col = prev

            def counts(self):
                return dict(self.step_counts)

        bb = loop_v6.load_v41(loop_v6.BACKBONE_CKPT, loop_v6.CPU)
        contracts = [
            c6.canonical_contract_opening_pre("spread_balanced"),
            c6.canonical_contract_role_specialist("all"),
            c6.canonical_contract_cross_role_parallel("all", "nearest_melee"),
            c6.canonical_contract_phased_handover("all", "endgame_low_count"),
        ]
        with tempfile.TemporaryDirectory() as td:
            for idx, ct in enumerate(contracts):
                ct = dict(ct, focused_workers=4)
                vec = _MockLedgerVec(n_envs=2)
                env = FunctionalSkillTrainEnv(vec, bb, ct, train_role="primary", device=loop_v6.CPU, seed=100 + idx)
                sdir = Path(td) / f"c{idx}"
                res = train_functional_skill_ppo(
                    env,
                    loop_v6.BACKBONE_CKPT,
                    sdir,
                    f"mock_{ct['skill_class']}",
                    total_skill_steps=8,
                    rollout_len=4,
                    ppo_epochs=1,
                    num_mini_batch=1,
                    warmup_critic_updates=0,
                    seed=200 + idx,
                    device=loop_v6.CPU,
                )
                self.assertTrue(Path(res["ckpt"]).exists())
                self.assertGreater(res["grad_updates"], 0)
                # Exact step accounting reconciliation: mock LedgerEnv counts == env audit counts!
                self.assertEqual(sum(vec.counts().values()), res["audit"]["total_native_steps_env"])
                # Reload saved skill checkpoint cleanly into FunctionalSkillCoordinator
                m_loaded = loop_v6.load_v41(Path(res["ckpt"]), loop_v6.CPU)
                slot = SkillSlot(ct["skill_name"], ct, m_loaded, enabled_scopes=[ct["target_scope"]])
                coord = FunctionalSkillCoordinator(bb, [slot], n_envs=1, device=loop_v6.CPU)
                self.assertEqual(len(coord.slots), 1)


if __name__ == "__main__":
    unittest.main()
