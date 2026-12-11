"""Contracts for legal-observation routing and unchanged executor delegation."""
import copy
import math
import unittest

from hierarchical_coevolution.llm_bridge import validate_json, validate_schema
from hierarchical_coevolution.runtime import (
    CHOICES, FEATURES, PLAN_SCHEMA, PlanManager, choose, observable_features, validate_plan,
)


def unit(health=100, shield=0, *, max_health=100, max_shield=0,
         alive=True, ready=True):
    return {"alive": alive, "health": health, "shield": shield,
            "max_health": max_health, "max_shield": max_shield, "weapon_ready": ready}


def payload(allies=None, enemies=None, questions=None):
    return {
        "state": {
            "allies": allies if allies is not None else {"A0": unit(), "A1": unit()},
            "visible_enemies": enemies if enemies is not None else {"E0": unit()},
        },
        "questions": questions if questions is not None else {
            "A0": {"criteria": {"1": "stop", "6": "attack E0"}},
            "A1": {"criteria": {"1": "stop", "2": "north"}},
        },
    }


def plan():
    return {
        "schema_version": 1,
        "scope": "compiled_team_skill_selector",
        "rationale": "A test of routing contracts, not a tactical improvement claim.",
        "rules": [{"all": [{"feature": "mean_ally_hp", "op": "lt", "threshold": 0.5}],
                   "choice": "cover_retreat"}],
        "default_choice": "adaptive_balanced",
    }


class UntouchableHiddenState:
    def __getattribute__(self, name):
        raise AssertionError("Hidden enemy state must not be inspected")


class FakeExecutor:
    """Stateful executor exposing observables of delegation, not game logic."""
    def __init__(self, **kwargs):
        self.kwargs = kwargs
        self.marker = object()
        self.actions = [6, 1]
        self.current_skill = None
        self.posture = "balanced"
        self.selection_calls = []
        self.step_calls = []
        self.committed = []
        self.resets = 0

    def reset(self):
        self.resets += 1
        self.current_skill = None

    def select(self, skill, priority_target=None, posture=None):
        self.selection_calls.append((skill, priority_target, posture))
        self.current_skill = skill
        if posture is not None:
            self.posture = posture

    def step(self, observations, n_agents):
        self.step_calls.append((observations, n_agents))
        return self.actions, {"native_event": "untouched", "native_steps": len(self.step_calls)}

    def commit_final_actions(self, actions):
        self.committed.append(actions)


class ObservableFeatureTests(unittest.TestCase):
    def test_uses_visible_information_and_excludes_dead_allies(self):
        observations = payload(
            allies={"A0": unit(20, 10, max_shield=100),
                    "A1": unit(80, ready=False), "A2": unit(0, alive=False)},
            enemies={"E0": unit(50, 10)},
        )
        observations["state"]["hidden_enemy_state"] = UntouchableHiddenState()
        observations["future_result"] = UntouchableHiddenState()
        features = observable_features(observations, 3)
        self.assertEqual(set(features), set(FEATURES))
        self.assertAlmostEqual(features["alive_fraction"], 2 / 3)
        self.assertAlmostEqual(features["mean_ally_hp"], (0.15 + 0.8) / 2)
        self.assertAlmostEqual(features["min_ally_hp"], 0.15)
        self.assertEqual(features["low_ally_fraction"], 0.5)
        self.assertEqual(features["available_attack_fraction"], 0.5)
        self.assertEqual(features["visible_enemy_count"], 1)
        self.assertAlmostEqual(features["visible_hp_ratio"], 110 / 60)
        self.assertEqual(features["ready_fraction"], 0.5)

    def test_no_visible_enemy_is_finite_and_does_not_imply_hidden_information(self):
        observations = payload(enemies={}, questions={
            "A0": {"criteria": {"1": "stop", "2": "north"}},
            "A1": {"criteria": {"1": "stop"}},
        })
        features = observable_features(observations, 2)
        self.assertEqual(features["visible_enemy_count"], 0)
        self.assertEqual(features["available_attack_fraction"], 0)
        self.assertEqual(features["visible_hp_ratio"], 10.0)
        self.assertTrue(all(math.isfinite(value) for value in features.values()))

    def test_all_dead_has_zero_living_features(self):
        observations = payload(allies={"A0": unit(0, alive=False),
                                      "A1": unit(0, alive=False)},
                               enemies={}, questions={})
        features = observable_features(observations, 2)
        self.assertTrue(all(value == 0 for value in features.values()))

    def test_input_not_mutated(self):
        observations = payload()
        previous = copy.deepcopy(observations)
        observable_features(observations, 2)
        self.assertEqual(observations, previous)


class PlanValidationTests(unittest.TestCase):
    def test_schema_is_supported_by_provider_bridge(self):
        validate_schema(PLAN_SCHEMA)
        validate_json(plan(), PLAN_SCHEMA)
        validate_plan(plan())

    def test_unknown_feature_and_operator_rejected(self):
        for field, value in (("feature", "hidden_enemy_hp"), ("op", "eval")):
            candidate = plan()
            candidate["rules"][0]["all"][0][field] = value
            with self.subTest(field=field), self.assertRaises(ValueError):
                validate_plan(candidate)

    def test_nonfinite_bool_and_out_of_range_thresholds_rejected(self):
        for value in (float("nan"), float("inf"), -float("inf"), True, False, -0.1, 1.1):
            candidate = plan()
            candidate["rules"][0]["all"][0]["threshold"] = value
            with self.subTest(threshold=value), self.assertRaises(ValueError):
                validate_plan(candidate)

    def test_unknown_skill_extra_fields_and_too_many_rules_rejected(self):
        invalid = []
        candidate = plan()
        candidate["default_choice"] = "invented_skill"
        invalid.append(candidate)
        candidate = plan()
        candidate["hidden_state"] = True
        invalid.append(candidate)
        candidate = plan()
        candidate["rules"] *= 5
        invalid.append(candidate)
        candidate = plan()
        candidate["schema_version"] = True
        invalid.append(candidate)
        for candidate in invalid:
            with self.subTest(candidate=candidate), self.assertRaises(ValueError):
                validate_plan(candidate)

    def test_ordered_first_match_and_all_conditions(self):
        candidate = plan()
        candidate["rules"][0]["all"].append(
            {"feature": "visible_enemy_count", "op": "ge", "threshold": 1})
        candidate["rules"].append({"all": [
            {"feature": "mean_ally_hp", "op": "le", "threshold": 0.5}],
            "choice": "focus_fire"})
        validate_plan(candidate)
        self.assertEqual(choose(candidate, {"mean_ally_hp": 0.2, "visible_enemy_count": 1}),
                         ("cover_retreat", 0))
        self.assertEqual(choose(candidate, {"mean_ally_hp": 0.2, "visible_enemy_count": 0}),
                         ("focus_fire", 1))
        self.assertEqual(choose(candidate, {"mean_ally_hp": 0.8, "visible_enemy_count": 1}),
                         ("adaptive_balanced", -1))


class ManagerBoundaryTests(unittest.TestCase):
    def test_decides_once_per_requested_boundary(self):
        manager = PlanManager(FakeExecutor, arm="llm", plan=plan(), plan_sha256="frozen")
        weak = payload(allies={"A0": unit(20), "A1": unit(20)})
        healthy = payload()
        manager.select("adaptive_focus_fire", posture="balanced")
        self.assertEqual(manager.manager.selection_calls, [])
        _, first = manager.step(weak, 2)
        self.assertEqual(manager.manager.selection_calls, [("cover_retreat", None, "balanced")])
        self.assertTrue(first["coevolution"]["decision_boundary"])
        _, second = manager.step(healthy, 2)
        self.assertEqual(len(manager.manager.selection_calls), 1)
        self.assertFalse(second["coevolution"]["decision_boundary"])
        self.assertEqual(second["coevolution"]["choice"], "cover_retreat")
        manager.select("adaptive_focus_fire", posture="balanced")
        manager.step(healthy, 2)
        self.assertEqual(manager.manager.selection_calls[-1],
                         ("adaptive_focus_fire", None, "balanced"))
        self.assertEqual(len(manager.manager.selection_calls), 2)

    def test_baseline_delegates_identity_and_state_without_action_replacement(self):
        manager = PlanManager(FakeExecutor, arm="baseline", max_steps=4, extra="preserved")
        direct = FakeExecutor(max_steps=4, extra="preserved")
        observations = payload()
        manager.select("adaptive_focus_fire", priority_target="E0", posture="balanced")
        direct.select("adaptive_focus_fire", priority_target="E0", posture="balanced")
        actions, telemetry = manager.step(observations, 2)
        direct_actions, direct_telemetry = direct.step(observations, 2)
        self.assertEqual(actions, direct_actions)
        self.assertIs(actions, manager.manager.actions)
        self.assertIs(manager.manager.step_calls[0][0], observations)
        self.assertEqual(manager.manager.selection_calls, direct.selection_calls)
        self.assertEqual(manager.manager.kwargs, direct.kwargs)
        self.assertEqual({k: v for k, v in telemetry.items() if k != "coevolution"}, direct_telemetry)
        self.assertIs(manager.marker, manager.manager.marker)
        manager.commit_final_actions(actions)
        self.assertIs(manager.manager.committed[0], actions)

    def test_reset_clears_pending_boundary_and_calls_executor_reset(self):
        manager = PlanManager(FakeExecutor, arm="llm", plan=plan())
        manager.select("adaptive_focus_fire")
        manager.reset()
        self.assertEqual(manager.manager.resets, 1)
        self.assertFalse(manager.pending)
        self.assertEqual(manager.choice, "adaptive_balanced")
        self.assertEqual(manager.rule_index, -1)
        self.assertEqual(manager.manager.selection_calls, [])


if __name__ == "__main__":
    unittest.main()
