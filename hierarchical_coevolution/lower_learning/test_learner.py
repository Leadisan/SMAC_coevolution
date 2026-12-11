"""Algorithm-boundary tests using synthetic data, never SC2 performance evidence."""
import copy
import json
from pathlib import Path
import tempfile
import unittest

import numpy as np
import torch

from hierarchical_coevolution.lower_learning import learner
from hierarchical_coevolution.lower_learning.inference import Policy


def dump(path, value):
    Path(path).write_text(json.dumps(value, allow_nan=False), encoding="utf-8")


class LearnerTests(unittest.TestCase):
    def setUp(self):
        self.temporary = tempfile.TemporaryDirectory(prefix="ctde-ppo-test-")
        self.root = Path(self.temporary.name)
        self.initial = self.root / "initial"
        learner.initialize(1701, 7, 9, 5, self.initial)
        self.policy = Policy(self.initial / "policy.json")
        self.export = self.policy.data

    def tearDown(self):
        self.temporary.cleanup()

    def rollout(self, *, transitions=12):
        rng = np.random.default_rng(17)
        states = rng.normal(size=(transitions + 1, 9)).astype(np.float32)
        rows = []
        for t in range(transitions):
            obs = rng.normal(size=(3, 7)).astype(np.float32)
            mask = (rng.random((3, 5)) > .35).astype(int)
            mask[:, 0] = 1
            actions, old_logp, old_value = self.policy.act(obs, states[t], mask, rng)
            terminal = t % 4 == 3 and t != transitions - 1 and t != 7
            boundary = t % 4 == 3 or t == transitions - 1
            reward = float((actions[0] == 1) - .25 + (t % 3) * .1)
            rows.append({
                "obs": obs.tolist(), "avail_actions": mask.tolist(),
                "actions": actions, "old_log_probs": old_logp,
                "actor_active": [True, True, False],
                "critic_obs": states[t].tolist(), "old_value": old_value,
                "reward_env": reward, "reward_aux": 0., "reward": reward,
                "next_critic_obs": ([0.] * 9 if terminal else states[t + 1].tolist()),
                "bootstrap_mask": 0 if terminal else 1,
                "trace_mask": 0 if boundary else 1,
            })
        return {"schema_version": 1, "seed": 1701, "arm": "none", "env_steps": 256,
                "policy_version": self.export["policy_version"], "checkpoint_sha256": self.export["checkpoint_sha256"],
                "transitions": rows}

    def update(self, batch, label):
        source = self.root / (label + ".json")
        dump(source, batch)
        return learner.update(self.initial / "checkpoint.pt", source, self.root / label)

    def test_torch_numpy_export_and_masked_sampling_agree(self):
        checkpoint = torch.load(self.initial / "checkpoint.pt", map_location="cpu", weights_only=True)
        actor, critic, _, _ = learner._models(checkpoint["config"])
        actor.load_state_dict(checkpoint["actor"])
        critic.load_state_dict(checkpoint["critic"])
        rng = np.random.default_rng(31)
        obs = rng.normal(size=(100, 7)).astype(np.float32)
        masks = rng.random((100, 5)) > .5
        masks[:, 0] = True
        states = rng.normal(size=(100, 9)).astype(np.float32)
        with torch.no_grad():
            logits = actor(torch.from_numpy(obs))
            dist = learner.masked_categorical(logits, torch.from_numpy(masks))
            values = critic(torch.from_numpy(states)).squeeze(-1).numpy()
            expected_logp = dist.logits.numpy()
        np.testing.assert_allclose(learner.numpy_forward(self.export["actor"], obs), logits.numpy(), atol=2e-6, rtol=0)
        np.testing.assert_allclose(learner.numpy_forward(self.export["critic"], states).ravel(), values, atol=2e-6, rtol=0)
        actual_logp, value = self.policy.evaluate(obs, states[0], masks)
        np.testing.assert_allclose(actual_logp, expected_logp, atol=2e-6, rtol=0)
        self.assertAlmostEqual(value, float(values[0]), places=6)
        for _ in range(20):
            actions, _, _ = self.policy.act(obs, states[0], masks, rng)
            self.assertTrue(masks[np.arange(len(actions)), actions].all())
        with self.assertRaisesRegex(ValueError, "no legal action"):
            learner.masked_categorical(logits, torch.zeros_like(logits, dtype=torch.bool))

    def test_gae_bootstrap_does_not_cross_option_or_truncation_boundaries(self):
        # Row 1 is truncated: value bootstrap is retained, the trace stops.
        # Row 2 is a true terminal: its arbitrarily large next value is ignored.
        advantages, returns = learner.compute_gae(
            [1, 3, 1], [1, 2, 100], [2, 4, 999], [1, 1, 0], [1, 0, 0],
            gamma=1., gae_lambda=1.)
        np.testing.assert_allclose(advantages, [7, 5, -99], atol=1e-6)
        np.testing.assert_allclose(returns, [8, 7, 1], atol=1e-6)
        with self.assertRaisesRegex(ValueError, "stop the trace"):
            learner.compute_gae([1], [0], [0], [1], [1])
        with self.assertRaisesRegex(ValueError, "true terminal"):
            learner.compute_gae([1, 2], [0, 0], [0, 0], [0, 0], [1, 0])

    def test_value_clipping_preserves_the_more_pessimistic_loss(self):
        # Unclipped prediction 1 is perfect, but its old prediction was 0;
        # clipped prediction .2 therefore determines the .5*.8^2 loss.
        value = learner.clipped_value_loss(torch.tensor([1.]), torch.tensor([0.]), torch.tensor([1.]))
        self.assertAlmostEqual(float(value), .32, places=6)

    def test_real_parameter_updates_are_deterministic_and_ignore_inactive_actor_rows(self):
        batch = self.rollout()
        first = self.update(batch, "first")
        second = self.update(copy.deepcopy(batch), "repeat")
        self.assertEqual(first["status"], "updated")
        self.assertTrue(first["trained"])
        self.assertEqual(first["policy_version"], 1)
        self.assertEqual(first["active_actor_samples"], 24)
        self.assertEqual(first["actor_optimizer_steps"], 4)
        self.assertEqual(first["critic_optimizer_steps"], 4)
        self.assertGreater(first["actor_parameter_delta_l2"], 0)
        self.assertGreater(first["critic_parameter_delta_l2"], 0)
        self.assertEqual(first["actor_parameter_sha256"], second["actor_parameter_sha256"])
        self.assertEqual(first["critic_parameter_sha256"], second["critic_parameter_sha256"])
        inactive_changed = copy.deepcopy(batch)
        for row in inactive_changed["transitions"]:
            row["obs"][2] = [500.] * 7
            row["old_log_probs"][2] = -500.
            row["avail_actions"][2] = [0] * 5
        third = self.update(inactive_changed, "inactive")
        self.assertEqual(first["actor_parameter_sha256"], third["actor_parameter_sha256"])
        self.assertEqual(first["critic_parameter_sha256"], third["critic_parameter_sha256"])

    def test_old_policy_mask_and_trace_corruption_are_rejected(self):
        batch = self.rollout()
        bad = copy.deepcopy(batch)
        bad["transitions"][0]["old_log_probs"][0] += .01
        with self.assertRaisesRegex(ValueError, "old log-prob mismatch"):
            self.update(bad, "bad_logp")
        bad = copy.deepcopy(batch)
        bad["transitions"][0]["old_value"] += .01
        with self.assertRaisesRegex(ValueError, "old value mismatch"):
            self.update(bad, "bad_value")
        bad = copy.deepcopy(batch)
        bad["checkpoint_sha256"] = "0" * 64
        with self.assertRaisesRegex(ValueError, "checkpoint hash mismatch"):
            self.update(bad, "bad_checkpoint")
        bad = copy.deepcopy(batch)
        row = bad["transitions"][0]
        row["avail_actions"][0][row["actions"][0]] = 0
        with self.assertRaisesRegex(ValueError, "illegal action"):
            self.update(bad, "bad_action")
        bad = copy.deepcopy(batch)
        bad["transitions"][0]["next_critic_obs"][0] += 1
        with self.assertRaisesRegex(ValueError, "discontinuous"):
            self.update(bad, "bad_trace")
        self.assertFalse((self.root / "bad_logp").exists())

    def test_empty_batch_skips_without_claiming_parameter_training(self):
        result = self.update(self.rollout(transitions=0), "empty")
        self.assertEqual(result["status"], "skipped")
        self.assertFalse(result["trained"])
        self.assertEqual(result["policy_version"], 0)
        self.assertEqual(result["actor_optimizer_steps"], 0)
        self.assertEqual(result["actor_parameter_delta_l2"], 0.)
        self.assertEqual(result["actor_parameter_sha256"], self.export["actor_parameter_sha256"])

    def test_second_batch_resumes_optimizer_and_requires_the_new_policy(self):
        old_batch = self.rollout()
        self.update(old_batch, "round1")
        self.initial = self.root / "round1"
        self.policy = Policy(self.initial / "policy.json")
        self.export = self.policy.data
        with self.assertRaisesRegex(ValueError, "stale rollout policy version"):
            self.update(old_batch, "stale")
        result = self.update(self.rollout(), "round2")
        self.assertEqual(result["policy_version"], 2)
        self.assertGreater(result["actor_parameter_delta_l2"], 0.)
        checkpoint = torch.load(self.root / "round2/checkpoint.pt", map_location="cpu", weights_only=True)
        self.assertTrue(all(float(v["step"]) == 8. for v in checkpoint["actor_optimizer"]["state"].values()))

    def test_output_directories_are_not_overwritten(self):
        with self.assertRaises(FileExistsError):
            learner.initialize(1701, 7, 9, 5, self.initial)


if __name__ == "__main__":
    unittest.main()
