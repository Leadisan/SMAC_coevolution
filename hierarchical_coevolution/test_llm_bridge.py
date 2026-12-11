"""Offline checks for validation, immutable evidence, and credential redaction."""
import json
from pathlib import Path
import tempfile
import unittest

from hierarchical_coevolution.llm_bridge import (
    CodexJSONBridge, LLMBridgeError, exploration_schema, sanitize,
    validate_json, validate_schema,
)


class BridgeTests(unittest.TestCase):
    def test_nested_credentials_redacted_but_usage_retained(self):
        data = {"access_token": "never_print_this", "input_tokens": 19,
                "nested": [{"Authorization": "Bearer a-secret", "text": "Bearer a-secret"}]}
        clean = sanitize(data)
        self.assertNotIn("never_print_this", json.dumps(clean))
        self.assertNotIn("a-secret", json.dumps(clean))
        self.assertEqual(clean["input_tokens"], 19)

    def test_unenforced_schema_rejected(self):
        with self.assertRaises(LLMBridgeError):
            validate_schema({"type": "string", "pattern": "secret"})
        with self.assertRaises(LLMBridgeError):
            validate_schema({"type": "object", "properties": {}, "required": []})

    def test_closed_proposal_and_unimplemented_goal(self):
        schema = exploration_schema(["focus_fire"], ["reduce_target_switches"])
        validate_schema(schema)
        value = {key: "test" for key in schema["properties"]}
        value.update(reference_skill="focus_fire", goal_template="reduce_target_switches",
                     success_measure="paired_full_episode_win_difference", implementation_status="proposal_only")
        validate_json(value, schema)
        with self.assertRaises(LLMBridgeError):
            validate_json({**value, "goal_template": "unimplemented"}, schema)
        with self.assertRaises(LLMBridgeError):
            validate_json({**value, "extra": True}, schema)

    def test_boolean_is_not_integer(self):
        with self.assertRaises(LLMBridgeError):
            validate_json(True, {"type": "integer", "minimum": 0})

    def test_dry_preparation_never_invokes_provider_and_never_overwrites(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            # A non-executable file ensures any accidental provider call fails.
            fake = root / "not_executable"
            fake.write_text("must not execute")
            bridge = CodexJSONBridge(executable=fake)
            target = root / "request"
            kwargs = dict(kind="skill_plan", payload={"api_key": "do_not_save"},
                          schema={"type": "string", "minLength": 1},
                          output_dir=target, instructions="Return a choice.")
            metadata = bridge.request(**kwargs)
            self.assertEqual(metadata["provider_requests"], 0)
            self.assertNotIn("do_not_save", (target / "prompt.txt").read_text())
            with self.assertRaises(FileExistsError):
                bridge.request(**kwargs)

    def test_provider_result_is_validated_and_raw_output_removed(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            fake = root / "fake_codex"
            fake.write_text("#!/usr/bin/env python3\nimport sys,json\nfrom pathlib import Path\n"
                            "p=Path(sys.argv[sys.argv.index('--output-last-message')+1])\n"
                            "sys.stdin.read()\np.write_text(json.dumps({'choice':'allowed'}))\n"
                            "print(json.dumps({'type':'turn.completed','usage':{'input_tokens':7}}))\n")
            fake.chmod(0o700)
            bridge = CodexJSONBridge(executable=fake)
            target = root / "request"
            schema = {"type": "object", "additionalProperties": False,
                      "properties": {"choice": {"type": "string", "enum": ["allowed"]}},
                      "required": ["choice"]}
            result = bridge.request(kind="skill_plan", payload={}, schema=schema,
                                    output_dir=target, instructions="Choose.", approved=True)
            self.assertEqual(result["response"], {"choice": "allowed"})
            self.assertEqual(result["metadata"]["usage"]["input_tokens"], 7)
            self.assertFalse((target / "response.raw.json").exists())
            self.assertEqual(json.loads((target / "result.json").read_text())["status"], "complete")


if __name__ == "__main__":
    unittest.main()
