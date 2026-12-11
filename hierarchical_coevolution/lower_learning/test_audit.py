"""Synthetic audit corruption tests; these are not SC2 performance evidence."""
import copy
import json
from pathlib import Path
import tempfile
import unittest

from hierarchical_coevolution.lower_learning.audit import AuditError, canonical_sha, check_terminal, compare, validate_rollout


def fixture(*, count=8, ending="horizon", arm="guided"):
    contract = {"task_id": "withdraw_cover_8step_v1"}
    weights = {"withdraw_distance_gain": .025, "cover_target_attack_choice": .05,
               "withdraw_health_loss": .025}
    if arm == "none":
        weights = dict.fromkeys(weights, 0.)
    task = {"shared_contract": contract, "contract_sha256": canonical_sha(contract), "SHAPING": weights}

    def payload(t):
        def unit(h, pos, alive=True):
            return {"health": h, "shield": 0, "max_health": 100, "max_shield": 0,
                    "position": pos, "alive": alive}
        return {"state": {"game_loop": t * 8, "steps_remaining": (count if ending == "time_limit" else 100) - t,
                          "allies": {"u0": unit(70 - t, [-t, 0]), "u1": unit(100, [0, 1]),
                                     "u2": unit(0, [0, 0], False)},
                          "visible_enemies": {"e0": unit(100, [2, 0])}},
                "questions": {"u0": {"criteria": {"1": "stop", "2": "move", "6": "attack"}},
                              "u1": {"criteria": {"1": "stop", "2": "move", "6": "attack"}}}}

    rows, collection = [], []
    for t in range(count):
        final = t == count - 1
        reason = ending if final and ending in ("horizon", "withdraw_dead", "target_unavailable", "battle_terminal") else None
        before, after = payload(t), payload(t + 1)
        if reason == "withdraw_dead":
            after["state"]["allies"]["u0"].update(health=0, alive=False)
        if reason == "target_unavailable":
            after["state"]["visible_enemies"] = {}
        raw = {"withdraw_distance_gain": 0. if reason in ("withdraw_dead", "target_unavailable") else .5,
               "cover_target_attack_choice": 1.,
               "withdraw_health_loss": -(70-t)/100 if reason == "withdraw_dead" else -.01}
        aux = sum(raw[k] * weights[k] for k in weights)
        shared = {"episode_id": 1, "env_step": t+1, "actions": [2, 6, 0],
                  "true_terminal": reason == "battle_terminal", "time_limit": final and ending == "time_limit"}
        collection.append({**shared, "option_active": True})
        rows.append({**shared, "obs": [[1., t], [2., t], [0., t]],
                     "avail_actions": [[0, 1, 1, 0, 0, 0, 1], [0, 1, 1, 0, 0, 0, 1], [1, 0, 0, 0, 0, 0, 0]],
                     "old_log_probs": [-1., -1., 0.], "actor_active": [True, True, False],
                     "critic_obs": [float(t), 1.], "next_critic_obs": [float(t+1), 1.], "old_value": .2,
                     "reward_env": .1, "reward_aux": aux, "reward": .1+aux,
                     "bootstrap_mask": int(reason is None), "trace_mask": int(not final),
                     "option_id": "episode-1-option-1",
                     "option_before": {"protected": "u0", "target": "e0", "roles": {"u0": "withdraw", "u1": "cover"}, "elapsed": t},
                     "before_payload": before, "after_payload": after, "reward_components": raw,
                     "rollout_cut": final, "option_end_reason": reason})
    return {"schema_version": 1, "seed": 1701, "arm": arm, "policy_version": 0,
            "checkpoint_sha256": "a"*64, "env_steps": count,
            "collection_steps": collection, "transitions": rows}, task


class RolloutAuditTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory(prefix="lower-audit-")
        self.path = Path(self.temp.name)/"rollout.json"

    def tearDown(self):
        self.temp.cleanup()

    def audit(self, batch, task, **expectations):
        self.path.write_text(json.dumps(batch, allow_nan=False), encoding="utf-8")
        return validate_rollout(self.path, task, expected_env_steps=batch["env_steps"],
                                expected_start_env_step=1, **expectations)

    def test_finite_option_terminal_and_truncation_boundaries(self):
        for ending in ("horizon", "withdraw_dead", "target_unavailable", "battle_terminal", "time_limit", "rollout_cut"):
            with self.subTest(ending=ending):
                batch, task = fixture(count=8 if ending == "horizon" else 3, ending=ending)
                result = self.audit(batch, task)
                self.assertEqual(result["status"], "complete")
                self.assertEqual(result["active_actor_samples"], 2*batch["env_steps"])
                self.assertEqual(result["option_end_counts"], {ending: 1})
                batch["transitions"][-1]["bootstrap_mask"] ^= 1
                with self.assertRaisesRegex(AuditError, "bootstrap"):
                    self.audit(batch, task)

    def test_raw_reward_corruption_is_detected_independently(self):
        for component in ("withdraw_distance_gain", "cover_target_attack_choice", "withdraw_health_loss"):
            batch, task = fixture()
            batch["transitions"][0]["reward_components"][component] += .1
            with self.assertRaisesRegex(AuditError, "raw reward"):
                self.audit(batch, task)
        batch, task = fixture()
        batch["transitions"][0]["reward_aux"] += .01
        batch["transitions"][0]["reward"] += .01
        with self.assertRaisesRegex(AuditError, "auxiliary reward"):
            self.audit(batch, task)

    def test_dead_actor_and_native_action_mask(self):
        batch, task = fixture()
        batch["transitions"][0]["actor_active"][2] = True
        with self.assertRaisesRegex(AuditError, "actor-active"):
            self.audit(batch, task)
        batch, task = fixture()
        batch["transitions"][0]["avail_actions"][0][2] = 0
        with self.assertRaisesRegex(AuditError, "unavailable"):
            self.audit(batch, task)
        batch, task = fixture()
        # Native-mask actions need not all appear in filtered engine criteria.
        batch["transitions"][0]["avail_actions"][0][3] = 1
        self.assertEqual(self.audit(batch, task)["status"], "complete")

    def test_none_arm_has_no_shaping(self):
        batch, task = fixture(arm="none")
        self.assertEqual(self.audit(batch, task)["reward_aux_sum"], 0)
        task["SHAPING"]["withdraw_health_loss"] = .01
        with self.assertRaisesRegex(AuditError, "none arm"):
            self.audit(batch, task)

    def test_all_environment_steps_and_active_transitions_are_accounted(self):
        batch, task = fixture()
        batch["collection_steps"].pop()
        with self.assertRaisesRegex(AuditError, "budget"):
            self.audit(batch, task)
        batch, task = fixture()
        batch["transitions"].pop(1)
        with self.assertRaisesRegex(AuditError, "active collection"):
            self.audit(batch, task)

    def test_trace_cannot_cross_a_missing_step_or_wrong_state(self):
        batch, task = fixture()
        batch["transitions"][0]["next_critic_obs"][0] += .01
        with self.assertRaisesRegex(AuditError, "following state"):
            self.audit(batch, task)
        batch, task = fixture()
        batch["transitions"][1]["option_before"]["elapsed"] += 1
        with self.assertRaisesRegex(AuditError, "skips a step"):
            self.audit(batch, task)

    def test_common_binding_cannot_change_mid_option(self):
        batch, task = fixture()
        batch["transitions"][1]["option_before"]["option_id"] = "unrelated"
        batch["transitions"][1]["option_id"] = "episode-1-option-2"
        with self.assertRaisesRegex(AuditError, "episode/option|more than one"):
            self.audit(batch, task)

    def test_wrong_checkpoint_and_seed_rejected(self):
        batch, task = fixture()
        with self.assertRaisesRegex(AuditError, "checkpoint_sha256"):
            self.audit(batch, task, expected_checkpoint_sha256="b"*64)
        with self.assertRaisesRegex(AuditError, "seed"):
            self.audit(batch, task, expected_seed=1702)

    def test_cadence_and_premature_time_limit_rejected(self):
        batch, task = fixture(count=3, ending="time_limit")
        batch["transitions"][-1]["after_payload"]["state"]["game_loop"] += 1
        with self.assertRaisesRegex(AuditError, "cadence"):
            self.audit(batch, task)
        batch, task = fixture(count=3, ending="time_limit")
        row = batch["transitions"][-1]
        row["before_payload"]["state"]["steps_remaining"] = 2
        row["after_payload"]["state"]["steps_remaining"] = 1
        with self.assertRaisesRegex(AuditError, "time limit"):
            self.audit(batch, task)

    def test_raw_smac_terminal_distinguishes_victory_loss_and_time_limit(self):
        for won, allies, enemies, true in ((True,1,5,True),(False,5,2,True),(False,1,1,False)):
            row = {"terminated":True,"info":{"battle_won":won,"dead_allies":allies,"dead_enemies":enemies},
                   "true_terminal":true,"time_limit":not true,"episode_steps":150,"episode_limit":150}
            check_terminal(row,5,5)
            row["true_terminal"] = not true
            with self.assertRaisesRegex(AuditError,"raw SMAC"):
                check_terminal(row,5,5)

    def test_paired_statistics_keep_discordant_games_and_scene_count(self):
        reference = {str(i):{"outcome":"win" if i < 2 else "loss"} for i in range(4)}
        candidate = {str(i):{"outcome":"win" if i in (0,2,3) else "loss"} for i in range(4)}
        result = compare(reference,candidate)
        self.assertEqual((result["games"],result["gains"],result["losses"],result["net_wins"]),(4,2,1,1))
        self.assertEqual(result["win_rate_difference"],.25)
        low,high = result["paired_difference_95_conservative_interval"]
        self.assertLess(low,.25); self.assertGreater(high,.25)


if __name__ == "__main__":
    unittest.main()
