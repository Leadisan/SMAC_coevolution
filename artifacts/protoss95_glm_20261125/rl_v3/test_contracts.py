"""Dynamic pair contracts through the real NumPy sampler, shard writer and Torch replay."""
from copy import deepcopy
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

from .paths import configure_runtime, RUNS

configure_runtime()
TEMP_PARENT = RUNS

import numpy as np
import torch

from .baseline import G_ARM_SHA256
from .contracts import Binding, ExitDecision
from .data import content_hash, shard_files
from .model import ActorCritic, Config, export_numpy
from .numpy_inference import NumpyPolicy
from .ppo_train import load_rollout, replay_check
from .rollout import LearningTeam, PairOption, truncated_observation, write_shard
from .test_features import trace_row, payload_from


BASE = [9, 5, 4, 1, 2]


def observed(step):
    row = trace_row(step + 1)
    for i in (2, 3, 4):
        row['allies'][f'u{i}'] = [74, [7. + i, 8. + .05*step], 80., 80., 0.]
        row['masks'][i] = row['masks'][0].copy()
    return payload_from(row)


class BaseCommands:
    snapshot = {}

    def act(self, payload, base_actions):
        return list(base_actions)


class ScheduledAdapter:
    """The fixture deliberately proposes competing bindings during an active option."""
    def try_bind(self, step, state, history):
        if not np.array_equal(history.base_action, BASE):
            raise AssertionError('the current G commands must be available before triggering')
        if step <= 2:
            units = (3, 0) if step == 0 else (1, 2)
            return Binding(units, 'e3', 'u2', 'first', min_steps=2)
        if step in (3, 4):
            return Binding((2, 4), 'e3', 'u4', 'protected_B', min_steps=2)
        if step == 5:
            return Binding((1, 3), 'e3', 'u2', 'empty', min_steps=2)
        if step in (6, 7):
            return Binding((4, 1), 'e3', 'u0', 'learner', min_steps=1)
        if step == 8:
            return Binding((1, 0), 'e3', 'u4', 'rebound', min_steps=2)
        return None

    def check_exit(self, step, state, binding):
        if step == 2:
            return ExitDecision('hard', 'fixture_hard')
        if step == 4:
            return ExitDecision('soft', 'fixture_soft')
        return None

    def action_mask(self, step, state, binding, legal):
        # A may move north or attack e3; B may move east. Actions 0 and 8 in
        # this proposal are deliberately forbidden by the native live mask.
        allowed = np.zeros((2, 11), dtype=bool)
        allowed[0, [0, 2, 9]] = True
        allowed[1, [4, 8]] = True
        if step in (5, 9):
            allowed[0] = False
            allowed[0, 0] = True
        if step % 2 == 0:
            return allowed
        by_slot = np.zeros((5, 11), dtype=bool)
        by_slot[list(binding.units)] = allowed
        return by_slot


def make_team(policy, adapter=None):
    with patch('rl_v3.rollout.FrozenG', BaseCommands), patch('rl_v3.rollout.assert_clean_g'):
        return LearningTeam(policy, mode='pair_option', sample_seed=7,
                            option=PairOption(adapter=ScheduledAdapter() if adapter is None else adapter))


class ContractTests(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(42)
        self.model = ActorCritic(Config(hidden_dim=8))
        # The actual stochastic Bernoulli head will stop at the seeded beat 7.
        with torch.no_grad():
            self.model.termination.weight.zero_()
            self.model.termination.bias.fill_(3.)
        work = tempfile.TemporaryDirectory(dir=TEMP_PARENT)
        self.addCleanup(work.cleanup)
        self.folder = Path(work.name)
        weights = self.folder / 'policy.npz'
        export_numpy(self.model, weights)
        self.policy = NumpyPolicy.load(weights)
        self.digest = content_hash(weights)

    def test_binding_masks_exits_and_shard_replay(self):
        team = make_team(self.policy)
        for t in range(9):
            issued = np.asarray(team.act(observed(t), BASE))
            row = team.records[-1]
            controlled = row['control_mask']
            np.testing.assert_array_equal(issued[~controlled], np.asarray(BASE)[~controlled])
            np.testing.assert_array_equal(row['effective_legal'][~np.isin(row['roles'], [1, 2])],
                                          row['legal'][~np.isin(row['roles'], [1, 2])])
            self.assertTrue(row['legal'][np.arange(5), issued].all())
            self.assertTrue(row['effective_legal'][controlled, issued[controlled]].all())
        rows = team.records
        for t in (0, 1):  # Identical A/B masks from contracts of both supported shapes.
            np.testing.assert_array_equal(rows[t]['roles'], [2, 0, 3, 1, 0])
            np.testing.assert_array_equal(rows[t]['binding_units'], [3, 0])
            np.testing.assert_array_equal(np.flatnonzero(rows[t]['effective_legal'][3]), [2, 9])
            np.testing.assert_array_equal(np.flatnonzero(rows[t]['effective_legal'][0]), [4])
            np.testing.assert_array_equal(np.flatnonzero(rows[t]['enemy_roles']), [3])
            np.testing.assert_array_equal(np.flatnonzero(rows[t]['protected_mask']), [2])
        self.assertEqual(rows[3]['roles'].tolist(), [0, 0, 1, 0, 2])
        self.assertEqual(rows[3]['protected_ally'], 4)
        self.assertTrue(rows[3]['protected_mask'][4])
        for t, kind, reason in ((2, 'hard', 'fixture_hard'), (4, 'soft', 'fixture_soft'),
                                (5, 'hard', 'empty_contract_mask')):
            self.assertEqual((str(rows[t]['exit_kind']), str(rows[t]['exit_reason'])), (kind, reason))
            self.assertFalse(rows[t]['roles'].any())
            self.assertFalse(rows[t]['control_mask'].any())
            self.assertFalse(rows[t]['termination_mask'])
            np.testing.assert_array_equal(rows[t]['effective_legal'], rows[t]['legal'])
        self.assertTrue(rows[7]['termination_mask'])
        self.assertEqual(rows[7]['termination_action'], 1)
        self.assertEqual(str(rows[7]['exit_kind']), 'learned')
        self.assertEqual(str(rows[7]['exit_reason']), 'learned_handover')
        self.assertFalse(rows[7]['control_mask'].any())
        self.assertLess(float(rows[7]['old_log_prob']), 0.)
        self.assertEqual(str(rows[8]['contract_id']), 'rebound')
        self.assertEqual(rows[8]['binding_units'].tolist(), [1, 0])
        terminal, bootstrap = team.final_observation(observed(9), BASE, bootstrap=True)
        rows[-1]['truncated'] = np.bool_(True)
        meta = dict(purpose='training', sampling='categorical_temperature_1', model_sha256=self.digest,
                    mode='pair_option', outcome='collector_truncation', initial_state_sha256='synthetic',
                    sample_seed=7, sc2_seed=123, g_arm_sha256=G_ARM_SHA256)
        path = self.folder / 'episode.npz'
        write_shard(path, team, meta, terminal, bootstrap)
        # The active binding is already clear on a forced exit, including a new
        # binding with no usable action on its first beat. Keep the exit identity
        # for that beat only, including after serializing the full episode.
        exits = {2: ([3, 0], 3, 2, 'first'), 4: ([2, 4], 3, 4, 'protected_B'),
                 5: ([1, 3], 3, 2, 'empty'), 7: ([4, 1], 3, 0, 'learner')}
        with np.load(path, allow_pickle=False) as archive:
            for t in range(len(rows)):
                units, enemy, protected, name = exits.get(t, ([-1, -1], -1, -1, ''))
                self.assertEqual(archive['exited_units'][t].tolist(), units)
                self.assertEqual(int(archive['exited_enemy'][t]), enemy)
                self.assertEqual(int(archive['exited_protected'][t]), protected)
                self.assertEqual(str(archive['exited_contract_id'][t]), name)
        ep, _ = load_rollout(shard_files([path])[0], self.digest, 1., .95)
        evidence = replay_check(self.model, [ep], 1, 'cpu')
        self.assertLess(evidence['max_joint_logp_error'], 1e-4)
        self.assertLess(evidence['max_value_error'], 1e-4)
        self.assertAlmostEqual(ep['returns'][-1], bootstrap, places=6)
        with self.assertRaisesRegex(ValueError, 'replay disagreement'):
            replay_check(self.model, [{**ep, 'effective_legal': ep['legal']}], 1, 'cpu')
        print('Dynamic contract Torch/NumPy replay', evidence, flush=True)

    def test_adapter_cannot_edit_binding_identity(self):
        alternatives = dict(units=(4, 2), target_enemy='e2', protect_ally='u4',
                            contract_id='changed', max_steps=5, min_steps=0, started_at=17)

        class MutatingAdapter(ScheduledAdapter):
            def __init__(self, stage, field, value):
                self.stage, self.field, self.value = stage, field, value

            def action_mask(self, step, state, binding, legal):
                allowed = super().action_mask(step, state, binding, legal)
                if self.stage == 'mask':
                    setattr(binding, self.field, self.value)
                return allowed

            def check_exit(self, step, state, binding):
                if self.stage == 'exit':
                    setattr(binding, self.field, self.value)
                return None

        for stage in ('mask', 'exit'):
            for field, value in alternatives.items():
                with self.subTest(stage=stage, field=field):
                    team = make_team(self.policy, MutatingAdapter(stage, field, value))
                    beat = 0 if stage == 'mask' else 1
                    if beat:
                        team.act(observed(0), BASE)
                    with self.assertRaisesRegex(ValueError, 'adapter changed binding identity'):
                        team.act(observed(beat), BASE)
                    self.assertEqual(len(team.records), beat)

        class MemoryAdapter(ScheduledAdapter):
            def check_exit(self, step, state, binding):
                binding.memory['count'] = binding.memory.get('count', 0) + 1
                binding.allow_termination = False
                return None

        team = make_team(self.policy, MemoryAdapter())
        for t in range(3):
            team.act(observed(t), BASE)
        self.assertEqual(team.option.binding.memory['count'], 2)
        self.assertFalse(team.records[-1]['termination_mask'])
        self.assertTrue(team.records[-1]['control_mask'].any())

    def test_terminal_reason_preserves_never_triggered_and_prior_exit(self):
        class NeverBind(ScheduledAdapter):
            def try_bind(self, step, state, history):
                return None

        for adapter, steps, expected in ((NeverBind(), 1, 'not_triggered'),
                                         (ScheduledAdapter(), 3, 'fixture_hard'),
                                         (ScheduledAdapter(), 1, 'episode_end')):
            with self.subTest(reason=expected):
                team = make_team(self.policy, adapter)
                for t in range(steps):
                    team.act(observed(t), BASE)
                feature, value = team.final_observation(observed(steps), BASE, bootstrap=False)
                self.assertFalse(team.option.active)
                self.assertFalse(feature['roles'].any())
                self.assertEqual(value, 0.)
                self.assertEqual(team.option.reason, expected)

    def test_collector_preview_uses_next_proposal_without_an_environment_step(self):
        class Match:
            def __init__(self, team, payload):
                self.team, self.payload = team, payload
                self.previous = [1] * 5
                self.commits = self.environment_steps = 0

            def step(self):
                self.team.act(self.payload, BASE.copy())
                self.commits += 1
                self.environment_steps += 1

        team = make_team(self.policy)
        for t in range(8):
            team.act(observed(t), BASE)
        match = Match(team, observed(8))
        final, value = truncated_observation(match, team)
        np.testing.assert_array_equal(final['base_action'], BASE)
        np.testing.assert_array_equal(final['roles'], [2, 1, 0, 0, 3])
        self.assertTrue(np.isfinite(value))
        self.assertIs(match.team, team)
        self.assertEqual((match.commits, match.environment_steps), (0, 0))
        self.assertEqual(len(team.records), 8)

    def test_bootstrap_matches_next_actual_predecision(self):
        # All inputs and sampling RNG up to the collector boundary are identical.
        # The critic at s[t+1] must see the same bindings as on actual deployment.
        for boundary, meaning in ((2, 'hard exit'), (4, 'soft exit'), (5, 'empty intersection'),
                                  (7, 'before learned handover'), (8, 'new binding after handover'),
                                  (9, 'active binding loses all allowed actions')):
            with self.subTest(boundary=boundary, meaning=meaning):
                collecting = make_team(self.policy)
                continuing = make_team(self.policy)
                for t in range(boundary):
                    self.assertEqual(collecting.act(observed(t), BASE), continuing.act(observed(t), BASE))
                rng_before = deepcopy(collecting.rng.bit_generator.state)
                hidden_before = collecting.hidden.copy()
                final, value = collecting.final_observation(observed(boundary), BASE, bootstrap=True)
                continuing.act(observed(boundary), BASE)
                next_row = continuing.records[-1]
                for key in ('roles', 'enemy_roles', 'protected_mask', 'base_action', 'prev_exec_action', 'prev_base_action'):
                    np.testing.assert_array_equal(final[key], next_row[key], err_msg=meaning + ' ' + key)
                self.assertAlmostEqual(value, float(next_row['old_values']), places=6)
                self.assertEqual(len(collecting.records), boundary)
                self.assertEqual(collecting.rng.bit_generator.state, rng_before)
                np.testing.assert_array_equal(collecting.hidden, hidden_before)


if __name__ == '__main__':
    unittest.main()
