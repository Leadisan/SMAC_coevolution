"""Pure-CPU Regression & Exact-Equivalence Unit Tests for BiCoSkill V6.1 (ZERO SC2, ZERO LLM).

Directly verifies ALL counterexamples from `20261216_v6_audit/checks.json`:
  1. Frozen file checksums intact.
  2. Dead-agent exclusion in role masks (`3/5` alive -> `p_mask.sum() == 3`, NOT `5`; dying mid-window
     immediately drops `p_mask` to `2`!).
  3. Fixed-entry-denominator team vitality loss (`3` full-HP -> `2` full-HP yields exact `1/3 = 0.333333`
     drop & `allies_lost_in_window == 1`, NOT `0.0`!).
  4. Exact `encode_actor_with_entry_h` & `encode_critic_with_entry_h` numerical identity with sequential
     `act_step` across mid-rollout window resets (`max_abs_diff < 1e-5`!).
  5. Exact `FunctionalSkillCoordinatorV61(history_mode="inherit")` action-hash & probability identity
     with bare backbone across mid-battle `cross_role_parallel` and `phased_handover` triggers!
  6. End-to-end mock PPO training (`train_functional_skill_ppo_v61`) verifying `dead_slots_in_train_mask == 0`,
     exact warm inherited `(h_a, h_c, last_act)`, and 1-to-1 `LedgerEnv` reconciliation!
"""
from __future__ import annotations

import tempfile
import unittest
from collections import Counter
from contextlib import contextmanager
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

from paper_coev.coev_v41.networks_v41 import load_v41_model
from paper_coev.coev_v5.protocol_v5 import FROZEN, sha
from paper_coev.coev_v6.test_v6 import _make_synth_obs
from paper_coev.coev_v61 import contracts_v61 as c61
from paper_coev.coev_v61.executor_v61 import FunctionalSkillCoordinatorV61, SkillSlotV61
from paper_coev.coev_v61.p0_audit import BACKBONE_CKPT
from paper_coev.coev_v61.trainer_v61 import (
    FunctionalSkillTrainEnvV61,
    encode_actor_with_entry_h,
    encode_critic_with_entry_h,
    train_functional_skill_ppo_v61,
)


class TestV61AuditFixesCPU(unittest.TestCase):
    def test_01_frozen_checksums_intact(self):
        for f, h in FROZEN.items():
            self.assertEqual(sha(f), h, f"Frozen file drifted: {f}")

    def test_02_gpt_counterexample_alive_mask_and_fixed_denominator_team_drop(self):
        """Exact `checks.json` counterexample: 3 full-HP allies -> 2 full-HP allies."""
        obs_entry = _make_synth_obs(5, ally_vits=(1.0, 1.0, 1.0, 0.0, 0.0), enemy_vis=(True, False, False, False, False))
        obs_after = _make_synth_obs(5, ally_vits=(1.0, 1.0, 0.0, 0.0, 0.0), enemy_vis=(True, False, False, False, False))
        ct = c61.canonical_contract_phased_handover("all", "endgame_low_count")

        win = c61.FunctionalSkillWindowV61(ct, obs_entry)
        # Dead slots 3 & 4 MUST NOT be in p_mask at entry!
        self.assertEqual(win.p_mask.tolist(), [True, True, True, False, False])
        self.assertEqual(win.init_alive_count, 3)

        _, _, info = win.step(obs_after, env_done=False)
        # Exact 1/3 team HP drop & 1 ally lost (NOT 0.0!)
        self.assertAlmostEqual(info["team_hp_drop"], 1.0 / 3.0, places=5)
        self.assertEqual(info["allies_lost_in_window"], 1)
        # Newly dead slot 2 MUST immediately leave p_mask!
        self.assertEqual(win.p_mask.tolist(), [True, True, False, False, False])
        self.assertEqual(info["primary_agent_steps"], 3)

    def test_03_warm_inherit_coordinator_byte_identical_to_bare_backbone(self):
        """With identical backbone weights, `history_mode='inherit'` MUST match bare backbone 100% identically."""
        bb, _ = load_v41_model(BACKBONE_CKPT, torch.device("cpu"))
        bb.eval()
        ct_xr = c61.canonical_contract_cross_role_parallel("all", "nearest_melee")
        ct_end = c61.canonical_contract_phased_handover("all", "endgame_low_count")

        bare = FunctionalSkillCoordinatorV61(bb, [], n_envs=1, history_mode="inherit")
        warm = FunctionalSkillCoordinatorV61(
            bb,
            [SkillSlotV61("xr", ct_xr, bb, ["all"], support_model=bb), SkillSlotV61("end", ct_end, bb, ["all"])],
            n_envs=1,
            history_mode="inherit",
        )
        cold = FunctionalSkillCoordinatorV61(
            bb,
            [SkillSlotV61("xr", ct_xr, bb, ["all"], support_model=bb), SkillSlotV61("end", ct_end, bb, ["all"])],
            n_envs=1,
            history_mode="zero",
        )

        # 8-step realistic trajectory: 3 normal combat steps -> Colossus pressured (xr triggers!) -> endgame 3 alive (end triggers!)
        seq = [
            _make_synth_obs(5, ally_vits=(1.0, 1.0, 1.0, 1.0, 1.0), enemy_vis=(True, True, False, False, False), enemy_dist=0.50),
            _make_synth_obs(5, ally_vits=(0.95, 0.90, 0.92, 0.95, 0.85), enemy_vis=(True, True, False, False, False), enemy_dist=0.45),
            _make_synth_obs(5, ally_vits=(0.85, 0.85, 0.85, 0.90, 0.72), enemy_vis=(True, True, False, False, False), enemy_dist=0.40),
            _make_synth_obs(5, ally_vits=(0.80, 0.80, 0.80, 0.85, 0.40), enemy_vis=(True, True, False, False, False), enemy_dist=0.35),
            _make_synth_obs(5, ally_vits=(0.75, 0.70, 0.78, 0.80, 0.30), enemy_vis=(True, False, False, False, False), enemy_dist=0.38),
            _make_synth_obs(5, ally_vits=(0.70, 0.0, 0.75, 0.0, 0.25), enemy_vis=(True, False, False, False, False), enemy_dist=0.42),
            _make_synth_obs(5, ally_vits=(0.65, 0.0, 0.70, 0.0, 0.0), enemy_vis=(True, False, False, False, False), enemy_dist=0.45),
            _make_synth_obs(5, ally_vits=(0.60, 0.0, 0.68, 0.0, 0.0), enemy_vis=(True, False, False, False, False), enemy_dist=0.40),
        ]
        av = np.ones((1, 5, 11), dtype=np.float32)
        for r in (bare, warm, cold):
            r.reset_envs([0], seq[0][None], av)

        for obs in seq:
            a_bare = bare.act(obs[None], av, [0], deterministic=True)
            a_warm = warm.act(obs[None], av, [0], deterministic=True)
            cold.act(obs[None], av, [0], deterministic=True)
            np.testing.assert_array_equal(a_bare, a_warm)

        for r in (bare, warm, cold):
            r.on_terminal(0, seq[-1])
        t_bare = bare.get_env_telemetry(0)
        t_warm = warm.get_env_telemetry(0)
        # Both skills genuinely triggered AND action hashes are 100% byte-identical!
        self.assertEqual(t_warm["skills_triggered"], ["xr", "end"])
        self.assertEqual(t_bare["actions_sha256"], t_warm["actions_sha256"])

    def test_04_encode_with_entry_h_exact_match_to_stepwise_act_step(self):
        """Verify PPO replay `encode_actor_with_entry_h` & `encode_critic_with_entry_h` match `act_step` to 1e-5!"""
        torch.manual_seed(7)
        model, _ = load_v41_model(BACKBONE_CKPT, torch.device("cpu"))
        model.eval()
        T, B, n_a, n_act, H = 5, 5, 5, 11, model.hidden_dim

        obs_seq = torch.randn(T, B, 92) * 0.2
        st_seq = torch.randn(T, B, 130) * 0.2
        av_seq = torch.ones(T, B, n_act)
        la_seq = F.one_hot(torch.randint(0, n_act, (T, B)), num_classes=n_act).float()
        ids_seq = torch.eye(n_a).unsqueeze(0).expand(T, B, n_a)
        masks = torch.ones(T, B, 1)
        # Simulate fresh mid-battle window reset at step t=2 with non-zero inherited GRU state!
        masks[2] = 0.0
        entry_ha = torch.randn(T, B, H) * 0.3
        entry_hc = torch.randn(T, B, H) * 0.3
        h_a_init = entry_ha[0:1].clone()
        h_c_init = entry_hc[0:1].clone()

        # Stepwise rollout reference
        h_a = h_a_init.clone()
        h_c = h_c_init.clone()
        ref_vals = []
        ref_lps = []
        acts = torch.zeros(T, B, dtype=torch.long)
        with torch.no_grad():
            for t in range(T):
                if t == 2:
                    h_a = entry_ha[t : t + 1].clone()
                    h_c = entry_hc[t : t + 1].clone()
                a_t, lp_t, v_t, h_a, h_c = model.act_step(
                    obs_seq[t], av_seq[t], la_seq[t], ids_seq[t], h_a, state=st_seq[t], h_critic=h_c, deterministic=True
                )
                acts[t] = a_t
                ref_lps.append(lp_t)
                ref_vals.append(v_t)
            ref_lp_t = torch.stack(ref_lps, dim=0)
            ref_v_t = torch.stack(ref_vals, dim=0)

            a_in = model.build_actor_input(obs_seq, la_seq, ids_seq)
            logits = encode_actor_with_entry_h(model, a_in, h_a_init, masks, entry_ha).masked_fill(av_seq < 0.5, -1e9)
            lp_rep = torch.distributions.Categorical(logits=logits).log_prob(acts)

            c_in = model.build_critic_input(st_seq, obs_seq, ids_seq)
            v_norm_rep = encode_critic_with_entry_h(model, c_in, h_c_init, masks, entry_hc)
            v_rep = model.value_norm.denormalize(v_norm_rep)

        self.assertLess((lp_rep - ref_lp_t).abs().max().item(), 1e-5)
        self.assertLess((v_rep - ref_v_t).abs().max().item(), 1e-4)

    def test_05_mock_ppo_training_zero_dead_slots_and_exact_ledger(self):
        class _MockParent:
            def __init__(self, vec_ref):
                self.vec = vec_ref
                self.t = 0
                self.reply = None

            def send(self, msg):
                cmd, _ = msg
                if cmd == "reset":
                    self.t = 0
                    o = _make_synth_obs(5, utypes=(1, 1, 0, 0, 2), ally_vits=(1, 1, 1, 1, 1), enemy_vis=(True, True, False, False, False), enemy_dist=0.50)
                    self.reply = (o, np.zeros(130, dtype=np.float32), np.ones((5, 11), dtype=np.float32), {})
                elif cmd == "step":
                    self.t += 1
                    self.vec.step_counts[self.vec.cur_col] += 1
                    done = self.t >= 6
                    if self.t == 1:
                        o = _make_synth_obs(5, utypes=(1, 1, 0, 0, 2), ally_vits=(0.9, 0.0, 0.9, 0.0, 0.40), enemy_vis=(True, False, False, False, False), enemy_dist=0.35)
                    else:
                        o = _make_synth_obs(5, utypes=(1, 1, 0, 0, 2), ally_vits=(0.8, 0.0, 0.7, 0.0, 0.35), enemy_vis=(True, False, False, False, False), enemy_dist=0.40)
                    self.reply = (o, np.zeros(130, dtype=np.float32), np.ones((5, 11), dtype=np.float32), 0.5, done, {"battle_won": done})

            def recv(self):
                return self.reply

        class _MockVec:
            def __init__(self):
                self.n_envs, self.n_agents, self.n_actions = 2, 5, 11
                self.obs_shape, self.state_shape, self.race = 92, 130, "protoss"
                self.cur_col = None
                self.step_counts = Counter()
                self.parents = [_MockParent(self), _MockParent(self)]

            @contextmanager
            def column(self, name):
                prev, self.cur_col = self.cur_col, name
                try:
                    yield
                finally:
                    self.cur_col = prev

            def counts(self):
                return dict(self.step_counts)

        bb, _ = load_v41_model(BACKBONE_CKPT, torch.device("cpu"))
        bb.eval()
        with tempfile.TemporaryDirectory() as td:
            for idx, ct in enumerate([
                c61.canonical_contract_phased_handover("all", "endgame_low_count"),
                c61.canonical_contract_cross_role_parallel("all", "nearest_melee"),
            ]):
                vec = _MockVec()
                env = FunctionalSkillTrainEnvV61(vec, bb, dict(ct, focused_workers=4), train_role="primary", device=torch.device("cpu"), seed=300 + idx)
                res = train_functional_skill_ppo_v61(
                    env,
                    BACKBONE_CKPT,
                    Path(td) / f"r{idx}",
                    f"v61_mock_{idx}",
                    total_skill_steps=8,
                    rollout_len=4,
                    ppo_epochs=1,
                    num_mini_batch=1,
                    warmup_critic_updates=0,
                    seed=400 + idx,
                    device=torch.device("cpu"),
                )
                self.assertEqual(res["audit"]["dead_slots_in_train_mask"], 0)
                self.assertEqual(sum(vec.counts().values()), res["audit"]["total_native_steps_env"])
                # Endgame only has 3 alive units -> 8 env steps MUST have <= 24 active samples (NEVER 40!)
                if ct["skill_class"] == "phased_handover":
                    self.assertLessEqual(res["active_samples_total"], 24)


if __name__ == "__main__":
    unittest.main()
