"""Offline checks of study admission and the serialized initial LLM request."""
import contextlib
import copy
import io
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

from hierarchical_coevolution import study
from hierarchical_coevolution.llm_bridge import sanitize, validate_schema


def dump(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, allow_nan=False), encoding="utf-8")


class AuditAdmissionTests(unittest.TestCase):
    def setUp(self):
        self.temporary = tempfile.TemporaryDirectory()
        self.addCleanup(self.temporary.cleanup)
        self.root = Path(self.temporary.name)
        self.labels = {"A": "smoke/A", "B": "smoke/B"}
        dump(self.root / "protocol.json", {"version": "frozen"})
        self.audit = {"status": "complete", "errors": [], "runs": {},
                      "comparisons": {"A__vs__B": {"identity_passed": True}}}
        for label, relative in self.labels.items():
            path = self.root / relative
            for filename in ("run.json", "summary.json", "manifest.json", "episodes.json", "events.jsonl"):
                dump(path / filename, {"label": label, "artifact": filename})
            self.audit["runs"][label] = {
                "status": "complete", "path": str(path),
                "protocol_sha256": study.sha(self.root / "protocol.json"),
                "artifact_sha256": {
                    filename: study.sha(path / filename)
                    for filename in ("run.json", "summary.json", "manifest.json", "episodes.json", "events.jsonl")
                },
            }
        self.audit_path = self.root / "smoke_audit.json"
        dump(self.audit_path, self.audit)

    def invoke(self, identity=False):
        return study.require_audit(self.root, self.audit_path.name, self.labels, identity=identity)

    def test_complete_unchanged_audit_admitted(self):
        self.assertEqual(self.invoke(), self.audit)
        self.assertEqual(self.invoke(identity=True), self.audit)

    def test_failed_status_and_nonempty_errors_rejected(self):
        for changes in ({"status": "failed"}, {"errors": [{"message": "failed pairing"}]}):
            with self.subTest(changes=changes):
                dump(self.audit_path, {**self.audit, **changes})
                with self.assertRaisesRegex(ValueError, "Audit failed"):
                    self.invoke()

    def test_wrong_run_path_rejected_even_if_artifacts_match(self):
        candidate = copy.deepcopy(self.audit)
        candidate["runs"]["A"]["path"] = str(self.root / "development/A")
        dump(self.audit_path, candidate)
        with self.assertRaisesRegex(ValueError, "Wrong audited run path"):
            self.invoke()

    def test_missing_or_extra_audited_arm_rejected(self):
        for extra in (False, True):
            candidate = copy.deepcopy(self.audit)
            if extra:
                candidate["runs"]["C"] = copy.deepcopy(candidate["runs"]["A"])
            else:
                del candidate["runs"]["B"]
            with self.subTest(extra=extra):
                dump(self.audit_path, candidate)
                with self.assertRaisesRegex(ValueError, "Unexpected audited runs"):
                    self.invoke()

    def test_changed_artifact_rejected(self):
        dump(self.root / "smoke/A/events.jsonl", {"changed": True})
        with self.assertRaisesRegex(ValueError, "Audited artifact changed"):
            self.invoke()

    def test_changed_protocol_rejected(self):
        dump(self.root / "protocol.json", {"version": "modified after audit"})
        with self.assertRaisesRegex(ValueError, "Audit from different protocol"):
            self.invoke()

    def test_wrong_recorded_protocol_rejected(self):
        candidate = copy.deepcopy(self.audit)
        candidate["runs"]["B"]["protocol_sha256"] = "wrong"
        dump(self.audit_path, candidate)
        with self.assertRaisesRegex(ValueError, "Audit from different protocol"):
            self.invoke()

    def test_identity_requires_nonempty_successful_comparisons(self):
        for comparisons in ({}, {"A__vs__B": {"identity_passed": False}}):
            with self.subTest(comparisons=comparisons):
                dump(self.audit_path, {**self.audit, "comparisons": comparisons})
                with self.assertRaisesRegex(ValueError, "Baseline identity failed"):
                    self.invoke(identity=True)


class ProposalIntegrationTests(unittest.TestCase):
    def test_initial_payload_is_strict_json_and_excludes_future_episode_data(self):
        calls = []
        response = {
            "schema_version": 1, "scope": "compiled_team_skill_selector",
            "rationale": "Offline integration fixture; no performance claim.",
            "rules": [], "default_choice": "adaptive_balanced",
        }

        class FakeBridge:
            def __init__(self, **kwargs):
                self.configuration = kwargs

            def request(self, **kwargs):
                # Exercise the strict boundary that rejected tuple-valued ranges.
                cleaned = sanitize(kwargs["payload"])
                validate_schema(kwargs["schema"])
                encoded = json.dumps(cleaned, allow_nan=False)
                if "future_outcome_sentinel" in encoded or "sampled_hidden_position" in encoded:
                    raise AssertionError("Initial planner must not see future/sample episode data")
                calls.append({**kwargs, "payload": cleaned, "configuration": self.configuration})
                return {"response": copy.deepcopy(response), "metadata": {"usage": {"input_tokens": 0}}}

        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            protocol = {"maximum_llm_requests_including_retries": 6,
                        "llm_model": "offline_fixture", "llm_effort": "medium"}
            dump(root / "protocol.json", protocol)
            config = {
                "map_name": "10gen_protoss", "step_mul": 8, "move_amount": 2,
                "difficulty": "7", "use_unit_ranges": True, "min_attack_range": 2,
                "unit_balance": "native", "capability_config": {
                    "n_units": 5, "n_enemies": 5,
                    "team_gen": {"dist_type": "weighted_teams", "unit_types": ["stalker", "zealot", "colossus"]},
                    "start_positions": {"dist_type": "surrounded_and_reflect"},
                },
                "sampled_hidden_position": "must be excluded by public_brief",
            }
            dump(root / "development.json", {
                "env_args": config,
                "episodes": [{"future_outcome_sentinel": "win", "sampled_hidden_position": [4, 7]}],
            })
            with patch.object(study, "check_sources", return_value=protocol), \
                 patch.object(study, "CodexJSONBridge", FakeBridge), \
                 patch.object(study, "development_feedback", side_effect=AssertionError("Initial phase has no feedback")), \
                 patch.object(study, "require_audit", side_effect=AssertionError("Initial phase has no rollout audit")), \
                 contextlib.redirect_stdout(io.StringIO()):
                study.propose(root, "initial", 1)
            self.assertEqual(len(calls), 1)
            self.assertEqual(calls[0]["kind"], "skill_plan")
            self.assertTrue(calls[0]["approved"])
            self.assertEqual(calls[0]["configuration"]["model"], "offline_fixture")
            supplied = calls[0]["payload"]
            self.assertTrue(all(isinstance(bounds, list) for bounds in supplied["feature_ranges"].values()))
            self.assertNotIn("feedback", supplied)
            self.assertNotIn("previous_plan", supplied)
            self.assertNotIn("episodes", supplied)
            self.assertEqual(study.read(root / "plans/initial.json"), response)
            frozen = study.read(root / "plans/initial_freeze.json")
            self.assertEqual(frozen["sha256"], study.sha(root / "plans/initial.json"))
            self.assertEqual(frozen["protocol_sha256"], study.sha(root / "protocol.json"))
            self.assertFalse(frozen["confirmation_accessed"])


if __name__ == "__main__":
    unittest.main()
