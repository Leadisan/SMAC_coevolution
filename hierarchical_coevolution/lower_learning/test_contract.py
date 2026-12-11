"""Observable task binding, shaping proxies, termination and actor input contracts."""
import copy
import unittest

import numpy as np

from hierarchical_coevolution.lower_learning.contract import (
    MAX_TOTAL_WEIGHT, REWARD_TEMPLATES, SHARED_CONTRACT,
    bind_option, hp, inputs, option_end, reward_components,
)
from hierarchical_coevolution.lower_learning.task_spec import build_task_schema


def unit(health=100, position=(0, 0), *, shield=0, max_health=100,
         max_shield=0, alive=True):
    return {"health": health, "max_health": max_health, "shield": shield,
            "max_shield": max_shield, "alive": alive,
            "position": list(position), "weapon_cooldown_loops": 0}


def payload():
    return {
        "state": {
            "allies": {"u0": unit(70), **{f"u{i}": unit(100, (i, 0)) for i in range(1, 5)}},
            "visible_enemies": {"e0": unit(100, (2, 0)), "e3": unit(100, (4, 0))},
        },
        "questions": {f"u{i}": {"criteria": {"1": "stop", "2": "move", "6": "attack e0", "9": "attack e3"}}
                      for i in range(5)},
    }


class FakeEnv:
    n_agents = 5
    n_enemies = 5
    n_actions = 11
    obs_size = 92
    state_size = 130

    def __init__(self):
        self.global_marker = 0.0

    def get_obs_agent(self, index):
        return np.full(self.obs_size, index / 10, dtype=np.float32)

    def get_state(self):
        return np.full(self.state_size, self.global_marker, dtype=np.float32)


class BindingTests(unittest.TestCase):
    def test_effective_health_fraction_and_numeric_tie_breaks(self):
        observations = payload()
        observations["state"]["allies"] = {
            "u10": unit(70), "u2": unit(70), "u0": unit(90),
        }
        observations["questions"] = {"u0": {"criteria": {"6": "attack"}}}
        observations["state"]["visible_enemies"] = {
            "e10": unit(100, (2, 0)), "e2": unit(100, (-2, 0)),
        }
        option = bind_option(observations)
        self.assertEqual(option["protected"], "u2")
        self.assertEqual(option["target"], "e2")
        self.assertEqual(option["roles"], {"u10": "cover", "u2": "withdraw", "u0": "cover"})
        self.assertEqual(option["elapsed"], 0)
        self.assertAlmostEqual(hp(unit(80, shield=10, max_shield=100)), 0.45)

    def test_entry_threshold_visible_target_and_legal_attack_requirements(self):
        observations = payload()
        observations["state"]["allies"]["u0"]["health"] = 80
        self.assertIsNotNone(bind_option(observations))
        observations["state"]["allies"]["u0"]["health"] = 80.01
        self.assertIsNone(bind_option(observations))
        observations = payload()
        observations["state"]["visible_enemies"] = {}
        self.assertIsNone(bind_option(observations))
        observations = payload()
        observations["questions"] = {name: {"criteria": {"1": "stop", "2": "move"}}
                                     for name in observations["state"]["allies"]}
        self.assertIsNone(bind_option(observations))

    def test_dead_allies_do_not_bind_roles_or_make_entry_possible(self):
        observations = payload()
        for index in range(1, 5):
            observations["state"]["allies"][f"u{index}"] = unit(0, alive=False)
            del observations["questions"][f"u{index}"]
        self.assertIsNone(bind_option(observations))
        observations["state"]["allies"]["u1"] = unit(100)
        observations["questions"]["u1"] = {"criteria": {"1": "stop"}}
        option = bind_option(observations)
        self.assertEqual(option["roles"], {"u0": "withdraw", "u1": "cover"})


class RewardTests(unittest.TestCase):
    def test_known_transition_and_templates_agree(self):
        before = payload()
        option = bind_option(before)
        after = copy.deepcopy(before)
        after["state"]["allies"]["u0"] = unit(60, (-2, 0))
        actual = reward_components(before, after, option, [2, 6, 6, 6, 6])
        self.assertEqual(set(actual), set(REWARD_TEMPLATES))
        self.assertEqual(actual["withdraw_distance_gain"], 1.0)
        self.assertEqual(actual["cover_target_attack_choice"], 1.0)
        self.assertAlmostEqual(actual["withdraw_health_loss"], -0.1)

    def test_distance_clipped_and_hidden_target_has_no_distance_bonus(self):
        before = payload()
        option = bind_option(before)
        after = copy.deepcopy(before)
        after["state"]["allies"]["u0"]["position"] = [-30, 0]
        self.assertEqual(reward_components(before, after, option, [2, 1, 1, 1, 1])["withdraw_distance_gain"], 1)
        after["state"]["visible_enemies"] = {}
        self.assertEqual(reward_components(before, after, option, [2, 1, 1, 1, 1])["withdraw_distance_gain"], 0)
        after = copy.deepcopy(before)
        after["state"]["allies"]["u0"]["position"] = [2, 0]
        self.assertEqual(reward_components(before, after, option, [2, 1, 1, 1, 1])["withdraw_distance_gain"], -1)

    def test_attack_proxy_requires_bound_target_legal_choice_and_living_cover(self):
        before = payload()
        option = bind_option(before)
        before["state"]["allies"]["u2"] = unit(0, alive=False)
        del before["questions"]["u2"]
        del before["questions"]["u3"]["criteria"]["6"]
        # u1 legally chooses e0; u3's e0 action is absent from its menu;
        # u4 attacks e3.  The denominator is three currently living covers.
        actual = reward_components(before, copy.deepcopy(before), option, [1, 6, 0, 6, 9])
        self.assertAlmostEqual(actual["cover_target_attack_choice"], 1 / 3)

    def test_regeneration_not_rewarded_and_death_loses_remaining_health(self):
        before = payload()
        option = bind_option(before)
        after = copy.deepcopy(before)
        after["state"]["allies"]["u0"]["health"] = 80
        self.assertEqual(reward_components(before, after, option, [1] * 5)["withdraw_health_loss"], 0)
        after["state"]["allies"]["u0"] = unit(0, (-30, 0), alive=False)
        components = reward_components(before, after, option, [1] * 5)
        self.assertAlmostEqual(components["withdraw_health_loss"], -0.7)
        self.assertEqual(components["withdraw_distance_gain"], 0)


class TerminationAndInputTests(unittest.TestCase):
    def test_fixed_termination_reasons_and_priority(self):
        observations = payload()
        option = bind_option(observations)
        self.assertIsNone(option_end(option, observations, False))
        option["elapsed"] = 7
        self.assertIsNone(option_end(option, observations, False))
        option["elapsed"] = 8
        self.assertEqual(option_end(option, observations, False), "horizon")
        lost_target = copy.deepcopy(observations)
        del lost_target["state"]["visible_enemies"][option["target"]]
        self.assertEqual(option_end(option, lost_target, False), "target_unavailable")
        dead_withdraw = copy.deepcopy(lost_target)
        dead_withdraw["state"]["allies"][option["protected"]] = unit(0, alive=False)
        self.assertEqual(option_end(option, dead_withdraw, False), "withdraw_dead")
        self.assertEqual(option_end(option, dead_withdraw, True), "battle_terminal")

    def test_actor_global_state_separation_and_current_pilot_shapes(self):
        observations = payload()
        previous = copy.deepcopy(observations)
        option = bind_option(observations)
        env = FakeEnv()
        actor0, critic0 = inputs(env, observations, option, [1] * 5)
        env.global_marker = 999
        actor1, critic1 = inputs(env, observations, option, [1] * 5)
        self.assertEqual(actor0.shape, (5, 124))
        self.assertEqual(critic0.shape, (151,))
        np.testing.assert_array_equal(actor0, actor1)
        self.assertFalse(np.array_equal(critic0, critic1))
        self.assertEqual(observations, previous)

    def test_same_geometry_different_target_slots_remain_identifiable(self):
        observations = payload()
        observations["state"]["visible_enemies"]["e3"] = copy.deepcopy(observations["state"]["visible_enemies"]["e0"])
        option0 = bind_option(observations)
        option3 = {**option0, "target": "e3"}
        actor0, _ = inputs(FakeEnv(), observations, option0, [1] * 5)
        actor3, _ = inputs(FakeEnv(), observations, option3, [1] * 5)
        np.testing.assert_array_equal(actor0[:, :-5], actor3[:, :-5])
        np.testing.assert_array_equal(actor0[:, -5:], [[1, 0, 0, 0, 0]] * 5)
        np.testing.assert_array_equal(actor3[:, -5:], [[0, 0, 0, 1, 0]] * 5)
        np.testing.assert_array_equal(actor0[:, -10:-5], [[1, 0, 0, 0, 0]] * 5)

    def test_unseen_bound_target_has_no_broadcast_position_or_health(self):
        observations = payload()
        option = bind_option(observations)
        del observations["state"]["visible_enemies"][option["target"]]
        env = FakeEnv()
        actor, _ = inputs(env, observations, option, [1] * 5)
        # role bits then target dx,dy,health,visible flag; identity remains known.
        np.testing.assert_array_equal(actor[:, env.obs_size + 2:env.obs_size + 6], np.zeros((5, 4)))
        np.testing.assert_array_equal(actor[:, -5:], [[1, 0, 0, 0, 0]] * 5)

    def test_actual_shared_contract_compiles_with_fixed_templates(self):
        schema = build_task_schema(SHARED_CONTRACT, REWARD_TEMPLATES)
        self.assertEqual(schema["properties"]["execution_mode"]["const"], "primitive_joint_actions")
        self.assertEqual(MAX_TOTAL_WEIGHT, 0.1)


if __name__ == "__main__":
    unittest.main()
