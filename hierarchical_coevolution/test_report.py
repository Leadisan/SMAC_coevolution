"""Report gates must reject stale evidence and distinguish partial completion."""
import json
from pathlib import Path
import tempfile
import unittest

from hierarchical_coevolution.audit import AuditError, audit_runs, sha
from hierarchical_coevolution.report import build_status, llm_digest, verify_audit, verify_frozen_response, verify_llm_results
from hierarchical_coevolution.test_audit import fixture, write, change_json


class ReportTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.study = Path(self.temp.name) / "study"
        (self.study / "smoke").mkdir(parents=True)
        self.a = fixture(self.study / "smoke/A")
        self.b = fixture(self.study / "smoke/B", arm="B")
        manifest = json.loads((self.a / "manifest.json").read_text())
        self.protocol = {"date": "2026-11-16", "execution_source_hashes": {"runtime.py": "frozen"},
                         "splits": {"smoke": {"sha256": manifest["sha256"], "count": 2}},
                         "schedule": {"smoke": ["A", "B"]}, "maximum_games": 4,
                         "lower_executors_trained": False, "llm_parameters_trained": False,
                         "llm_model": "fixture", "llm_effort": "medium",
                         "maximum_llm_requests_including_retries": 6, "expected_successful_llm_requests": 3}
        write(self.study / "protocol.json", self.protocol)
        for directory in (self.a, self.b):
            change_json(directory / "run.json", lambda data: data["coevolution"].update(protocol_sha256=sha(self.study / "protocol.json")))
        write(self.study / "smoke_audit.json", audit_runs({"A": self.a, "B": self.b}))

    def tearDown(self):
        self.temp.cleanup()

    def llm_fixture(self):
        directory = self.study / "llm/initial_attempt1"
        directory.mkdir(parents=True)
        inputs, schema = {"legal": "fixture"}, {"type": "object"}
        response = {"schema_version": 1, "scope": "compiled_team_skill_selector", "rationale": "fixture",
                    "rules": [], "default_choice": "adaptive_balanced"}
        for name, value in (("input", inputs), ("schema", schema), ("response", response)):
            write(directory / (name + ".json"), value)
        (directory / "prompt.txt").write_text("fixture prompt")
        result = {"status": "complete", "kind": "skill_plan", "provider_requests": 1,
                  "parameter_training": False, "tools_allowed": False, "model": "fixture", "effort": "medium",
                  "prompt_sha256": sha(directory / "prompt.txt"), "input_sha256": llm_digest(inputs),
                  "schema_sha256": llm_digest(schema), "response_sha256": llm_digest(response),
                  "usage": {"input_tokens": 10, "output_tokens": 5, "cached_input_tokens": 4, "reasoning_output_tokens": 2}}
        write(directory / "result.json", result)
        plans = self.study / "plans"
        plans.mkdir()
        write(plans / "initial.json", response)
        write(plans / "initial_freeze.json", {"sha256": sha(plans / "initial.json"),
                                               "protocol_sha256": sha(self.study / "protocol.json"),
                                               "source": "actual_llm_response", "confirmation_accessed": False,
                                               "llm_result": str(directory / "result.json")})
        return directory

    def test_valid_audit_hashes_rechecked(self):
        data = verify_audit(self.study, "smoke_audit.json", {"A": "smoke/A", "B": "smoke/B"})
        self.assertEqual(data["status"], "complete")
        change_json(self.a / "summary.json", lambda value: value.update(win_rate=0.99))
        with self.assertRaisesRegex(AuditError, "原始产物发生变化"):
            verify_audit(self.study, "smoke_audit.json", {"A": "smoke/A", "B": "smoke/B"})

    def test_failed_audit_file_does_not_pass_by_existence(self):
        change_json(self.study / "smoke_audit.json", lambda value: value.update(status="failed"))
        with self.assertRaisesRegex(AuditError, "审计未通过"):
            verify_audit(self.study, "smoke_audit.json", {"A": "smoke/A", "B": "smoke/B"})

    def test_incomplete_report_requires_explicit_partial(self):
        with self.assertRaisesRegex(AuditError, "--partial"):
            build_status(self.study)
        result = build_status(self.study, partial=True)
        self.assertEqual(result["status"], "partial")
        self.assertTrue(result["unfinished_or_invalid"])
        self.assertEqual(result["formal_totals"]["games"], 4)

    def test_usage_does_not_double_count_cached_or_reasoning_tokens(self):
        self.llm_fixture()
        result = verify_llm_results(self.study)
        self.assertEqual(result["input_plus_output_tokens"], 15)
        self.assertEqual(result["recorded_provider_requests"], 1)

    def test_frozen_plan_must_equal_actual_model_response(self):
        self.llm_fixture()
        verify_frozen_response(self.study, "plans/initial.json", "skill_plan")
        change_json(self.study / "plans/initial.json", lambda value: value.update(default_choice="focus_fire"))
        change_json(self.study / "plans/initial_freeze.json", lambda value: value.update(sha256=sha(self.study / "plans/initial.json")))
        with self.assertRaisesRegex(AuditError, "原始模型响应"):
            verify_frozen_response(self.study, "plans/initial.json", "skill_plan")

    def test_prompt_tamper_is_rejected(self):
        directory = self.llm_fixture()
        (directory / "prompt.txt").write_text("changed")
        with self.assertRaisesRegex(AuditError, "prompt 哈希"):
            verify_llm_results(self.study)


if __name__ == "__main__":
    unittest.main()
