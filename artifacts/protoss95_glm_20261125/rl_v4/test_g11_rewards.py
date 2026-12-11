"""G-11 reward scale/annealing and public-only option presets, CPU only."""
from copy import deepcopy
import json
import unittest
import numpy as np
from rl_v4.paths import HERE, configure_runtime
configure_runtime()
from rl_v4.native_reward import annealed_coefficient, native_bonus
from rl_v4.reward_sandbox import RewardSandbox, UNIT_RELATIONAL_KEYS
from rl_v4.zerg_option_shell import validate_schedule

METRICS = {}


def public_step():
    context = {key: 0 for key in UNIT_RELATIONAL_KEYS}
    for key in ('alive', 'next_alive', 'ally_kind', 'ally_hp', 'ally_hp_delta', 'next_ally_hp_delta',
                'ally_cd_ready4', 'ally_shot_observed', 'next_ally_shot_observed',
                'ally_nearest_bane_dist', 'ally_nearest_ally_dist', 'ally_can_attack_bane',
                'ally_can_attack_any', 'actions'):
        context[key] = [0]*5
    context['latent_z'] = -1
    context['option_step'] = -1
    return context


class G11RewardTests(unittest.TestCase):
    def test_native_step_only_scaling_clip_and_active_mask(self):
        episode = dict(valid=np.ones(5, bool), native_rewards=np.asarray([2., -4., 100., 1., 200.], np.float32),
                       control_mask=np.zeros((5, 5), bool), environment_rewards=np.asarray([0, 0, 0, 0, 1], np.float32))
        episode['control_mask'][1:3, 0] = True
        original = deepcopy(episode)
        expected = np.asarray([.05, -.1, .25, .025, 0.])
        # Input is the recorded float32 native reward, so allow its arithmetic
        # rounding while checking the actual coefficient/scale/clip semantics.
        np.testing.assert_allclose(native_bonus(episode, .5), expected, rtol=0, atol=1e-8)
        np.testing.assert_allclose(native_bonus(episode, .5, active_only=True), [0, -.1, .25, 0, 0], rtol=0, atol=1e-8)
        self.assertEqual(native_bonus(episode, .5, step_only=False)[-1], .25)
        for key in original:
            np.testing.assert_array_equal(episode[key], original[key])
        np.testing.assert_array_equal(native_bonus({'valid': np.ones(5, bool)}, 0), np.zeros(5))

    def test_linear_annealing_and_invalid_configuration(self):
        np.testing.assert_array_equal([annealed_coefficient(1., 0., g, 4) for g in range(7)],
                                      [1., .75, .5, .25, 0., 0., 0.])
        self.assertEqual(annealed_coefficient(.5), .5)
        for params in ((float('nan'),), (-1.,), (1., None, 0, 3), (1., 0., 0, 0), (1., 0., -1, 4)):
            with self.subTest(params=params), self.assertRaises(ValueError):
                annealed_coefficient(*params)
        ep = dict(valid=np.ones(2, bool), native_rewards=np.asarray([0., np.nan]))
        with self.assertRaises(ValueError): native_bonus(ep, .5)
        with self.assertRaises(ValueError): native_bonus({'valid': np.ones(2, bool)}, .5)

    def test_all_live_preset_is_legal_early_entry_and_shared_slot(self):
        cfg = json.loads((HERE/'schedules/p0_all_live_bane45.json').read_text())
        accepted = validate_schedule(cfg)
        self.assertEqual(accepted['target_slot'], 'bane_response')
        self.assertEqual(accepted['mode'], 'conditional')
        self.assertEqual(accepted['scope'], 'all_live')
        self.assertEqual(accepted['entry']['min_bane_dist_le'], 4.5)
        self.assertEqual(accepted['termination']['exit_bane_dist_gt'], 6.)
        self.assertEqual(accepted['termination']['max_window_beats'], 12)
        self.assertFalse(accepted['post_handover']['apply_fm_during_option'])

    def test_problem_reward_event_scale_cap_and_no_event_zero(self):
        sandbox = RewardSandbox.from_spec(str(HERE/'rewards/bane_problem_v2.py')+':reward',
                                          cap=.25, schema='unit_relational_v1')
        quiet = public_step()
        np.testing.assert_array_equal(sandbox.episode_rewards([quiet]*6), np.zeros(6))
        first, second, third = [deepcopy(quiet) for _ in range(3)]
        first['next_multi_ally_hit'] = 2
        second['ally_kind'][0] = 1
        second['next_ally_shot_observed'][0] = 1
        third['visible_bane_hp_drop'] = 30.
        measured = sandbox.episode_rewards([first, second, third])
        np.testing.assert_allclose(measured, [-.08, .015, .04], atol=1e-12, rtol=0)
        total = float(np.abs(measured).sum())
        self.assertGreaterEqual(total, .05)
        self.assertLessEqual(total, .25)
        capped = sandbox.episode_rewards([first, second, third]*4)
        self.assertAlmostEqual(float(np.abs(capped).sum()), .25, places=12)
        np.testing.assert_array_equal(sandbox.episode_rewards([first]*4, active=np.zeros(4, bool)), np.zeros(4))
        METRICS['public_event_example_abs_sum'] = total
        METRICS['public_event_cap_abs_sum'] = float(np.abs(capped).sum())

    def test_reward_ast_privileged_reads_and_code_execution_are_rejected(self):
        for source in ("def reward(ctx): return ctx['ctde_state'][0]",
                       "def reward(ctx): return ctx['global_state'][0]",
                       "def reward(ctx): return ctx['native_rewards'][0]",
                       "import os\ndef reward(ctx): return 0",
                       "def reward(ctx): return ctx.__class__",
                       "def reward(ctx):\n for i in [1]:\n  return i"):
            with self.subTest(source=source), self.assertRaises(ValueError):
                RewardSandbox(source, schema='unit_relational_v1')
        sandbox = RewardSandbox('def reward(ctx): return 0', schema='unit_relational_v1')
        context = public_step()
        context['ctde_state'] = [1]
        with self.assertRaises(ValueError): sandbox(context)


if __name__ == '__main__':
    unittest.main(verbosity=2)
