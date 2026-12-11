"""Offline fairness and schema checks; no provider or simulation calls."""
import copy
import unittest

from hierarchical_coevolution.llm_bridge import sanitize, validate_schema
from hierarchical_coevolution.lower_learning.task_spec import (
    CLAIM_SCOPE, EXECUTION_MODE, TaskSpecError, assert_matched_task, baseline_task,
    build_task_schema, compile_shaping, contract_sha256, validate_task,
)


CONTRACT = {
    "task_id": "withdraw_cover_fixture",
    "roles": {"withdraw": "fixed lowest-health eligible ally", "cover": "other living allies"},
    "goal": "Preserve a threatened ally while maintaining team offense.",
    "target_binding": "Fixed visible legal threat selected at entry.",
    "entry": {"low_health_threshold": 0.3, "requires_visible_legal_threat": True},
    "termination": {"max_steps": 8, "withdraw_unit_dead": True, "episode_end": True},
    "max_activations_per_episode": 1,
    "control_space": "all_participants_primitive_actions",
    "observation": "same legal actor features, role and goal",
    "policy_architecture": "same shared actor and critic",
    "initialization": "same parameter seed",
    "training_scenarios": "same frozen manifest",
    "environment_steps": 128,
}
TEMPLATES = {
    "withdraw_progress": {"description": "Implemented bounded visible-threat progress proxy.",
                          "allowed_weights": [0, 0.025, 0.05, 0.1]},
    "cover_opportunity": {"description": "Implemented bounded legal attack-opportunity proxy.",
                          "allowed_weights": [0, 0.025, 0.05, 0.1]},
}


def response(weights=None):
    return {
        "schema_version": 1,
        "execution_mode": EXECUTION_MODE,
        "claim_scope": CLAIM_SCOPE,
        "contract_sha256": contract_sha256(CONTRACT),
        "fixed_task_contract": copy.deepcopy(CONTRACT),
        "reward_weights": weights if weights is not None else {"withdraw_progress": 0.05, "cover_opportunity": 0.025},
        "rationale": "Test fixture, not a real model proposal.",
        "expected_benefit": "A falsifiable improvement hypothesis.",
        "possible_harm": "Proxy progress can fail to improve full-episode wins.",
    }


class TaskSpecTests(unittest.TestCase):
    def test_withdraw_cover_actual_template_names_and_weight_budget(self):
        contract = copy.deepcopy(CONTRACT)
        contract.update(
            roles={"withdraw": "lowest entry HP+shield-ratio living ally; tie ID",
                   "cover": "all other entry living allies"},
            target_binding="nearest entry team-visible enemy to withdraw; tie ID; fixed",
            entry={"minimum_living_allies": 2, "maximum_minimum_health_ratio": 0.8,
                   "minimum_visible_enemies": 1, "requires_any_ally_legal_attack": True},
            termination={"max_steps": 8, "withdraw_unit_dead": True,
                         "bound_target_invisible_or_dead": True, "episode_end": True},
        )
        templates = {
            "withdraw_distance_gain": {
                "description": "clip((distance_after-distance_before)/2,-1,1); missing=0",
                "allowed_weights": [0, 0.01, 0.025, 0.05]},
            "cover_target_attack_choice": {
                "description": "Cover units' legal bound-target attack choice fraction [0,1]; action proxy only.",
                "allowed_weights": [0, 0.01, 0.025, 0.05]},
            "withdraw_health_loss": {
                "description": "Negative adjacent withdraw HP+shield-ratio decrease [-1,0].",
                "allowed_weights": [0, 0.01, 0.025, 0.05]},
        }
        candidate = response()
        candidate.update(contract_sha256=contract_sha256(contract),
                         fixed_task_contract=copy.deepcopy(contract),
                         reward_weights={"withdraw_distance_gain": 0.05,
                                         "cover_target_attack_choice": 0.025,
                                         "withdraw_health_loss": 0.025})
        guided = compile_shaping(candidate, contract, templates, max_total_weight=0.1)
        assert_matched_task(baseline_task(contract, templates), guided)
        self.assertEqual(guided["SHAPING"], candidate["reward_weights"])
        candidate["reward_weights"] = {name: 0.05 for name in templates}
        with self.assertRaisesRegex(TaskSpecError, "total_weight_limit_exceeded"):
            compile_shaping(candidate, contract, templates, max_total_weight=0.1)

    def test_schema_strict_json_and_existing_bridge_compatible(self):
        schema = build_task_schema(CONTRACT, TEMPLATES)
        validate_schema(schema)
        self.assertEqual(sanitize(schema), schema)
        self.assertEqual(validate_task(response(), CONTRACT, TEMPLATES), response())

    def test_only_shaping_and_provenance_differ_between_arms(self):
        control = baseline_task(CONTRACT, TEMPLATES)
        guided = compile_shaping(response(), CONTRACT, TEMPLATES)
        assert_matched_task(control, guided)
        self.assertEqual(control["shared_contract"], guided["shared_contract"])
        self.assertEqual(control["contract_sha256"], guided["contract_sha256"])
        self.assertEqual(control["SHAPING"], {name: 0.0 for name in TEMPLATES})
        self.assertEqual(guided["SHAPING"], {"withdraw_progress": 0.05, "cover_opportunity": 0.025})
        self.assertFalse(guided["all_zero_shaping"])

    def test_llm_may_choose_zero_weights_without_forced_effect(self):
        zero = {name: 0 for name in TEMPLATES}
        control = baseline_task(CONTRACT, TEMPLATES)
        guided = compile_shaping(response(zero), CONTRACT, TEMPLATES)
        assert_matched_task(control, guided)
        self.assertEqual(control["SHAPING"], guided["SHAPING"])
        self.assertTrue(guided["all_zero_shaping"])
        self.assertEqual(guided["source"], "llm_selected_reward_weights")

    def test_llm_cannot_change_roles_goal_entry_termination_or_training_budget(self):
        for field, replacement in (
            ("roles", {"withdraw": "all allies", "cover": "none"}),
            ("goal", "Only retreat forever."),
            ("entry", {"low_health_threshold": 1.0, "requires_visible_legal_threat": False}),
            ("termination", {"max_steps": 99, "withdraw_unit_dead": False, "episode_end": True}),
            ("environment_steps", 256),
            ("initialization", "different parameter seed"),
        ):
            candidate = response()
            candidate["fixed_task_contract"][field] = replacement
            with self.subTest(field=field), self.assertRaises(TaskSpecError):
                compile_shaping(candidate, CONTRACT, TEMPLATES)

    def test_skill_reordering_and_unknown_reward_templates_rejected(self):
        candidate = response()
        candidate["execution_mode"] = "skill_reordering"
        with self.assertRaises(TaskSpecError):
            validate_task(candidate, CONTRACT, TEMPLATES)
        candidate = response()
        candidate["reward_weights"]["unimplemented_reward"] = 0.1
        with self.assertRaises(TaskSpecError):
            validate_task(candidate, CONTRACT, TEMPLATES)
        candidate = response()
        candidate["skill_sequence"] = ["focus_fire", "cover_retreat"]
        with self.assertRaises(TaskSpecError):
            validate_task(candidate, CONTRACT, TEMPLATES)

    def test_missing_template_bool_nonfinite_negative_and_off_grid_weights_rejected(self):
        for bad in (True, False, float("nan"), float("inf"), -0.1, 0.07, "0.05"):
            candidate = response()
            candidate["reward_weights"]["withdraw_progress"] = bad
            with self.subTest(value=bad), self.assertRaises(TaskSpecError):
                validate_task(candidate, CONTRACT, TEMPLATES)
        candidate = response()
        del candidate["reward_weights"]["cover_opportunity"]
        with self.assertRaises(TaskSpecError):
            validate_task(candidate, CONTRACT, TEMPLATES)

    def test_total_budget_rejects_without_renormalization(self):
        candidate = response({name: 0.1 for name in TEMPLATES})
        previous = copy.deepcopy(candidate)
        with self.assertRaisesRegex(TaskSpecError, "total_weight_limit_exceeded"):
            compile_shaping(candidate, CONTRACT, TEMPLATES, max_total_weight=0.15)
        self.assertEqual(candidate, previous)

    def test_contract_hash_and_generated_outputs_are_immutable_copies(self):
        candidate = response()
        candidate["contract_sha256"] = "different_contract"
        with self.assertRaises(TaskSpecError):
            validate_task(candidate, CONTRACT, TEMPLATES)
        guided = compile_shaping(response(), CONTRACT, TEMPLATES)
        guided["shared_contract"]["roles"]["withdraw"] = "changed after compilation"
        self.assertEqual(CONTRACT["roles"]["withdraw"], "fixed lowest-health eligible ally")
        with self.assertRaisesRegex(TaskSpecError, "compiled_contract_hash_mismatch"):
            assert_matched_task(baseline_task(CONTRACT, TEMPLATES), guided)

    def test_templates_must_be_implemented_finite_and_include_zero(self):
        for weights in ([0.1], [0, True], [0, float("inf")], [0, 0.0]):
            templates = copy.deepcopy(TEMPLATES)
            templates["withdraw_progress"]["allowed_weights"] = weights
            with self.subTest(weights=weights), self.assertRaises(TaskSpecError):
                build_task_schema(CONTRACT, templates)

    def test_non_json_or_credential_contract_rejected_before_provider(self):
        for value in ((1, 2), float("nan")):
            contract = {**CONTRACT, "bad_field": value}
            with self.subTest(value=value), self.assertRaises(TaskSpecError):
                build_task_schema(contract, TEMPLATES)
        with self.assertRaisesRegex(TaskSpecError, "redacted"):
            build_task_schema({**CONTRACT, "api_key": "must_not_be_part_of_task"}, TEMPLATES)


if __name__ == "__main__":
    unittest.main()
