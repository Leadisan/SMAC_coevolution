"""Reporting must preserve evidence completeness and never infer LLM training."""
import json
from pathlib import Path
import tempfile
import unittest

from . import audit, report


class ReportTests(unittest.TestCase):
    def test_rejects_incomplete_audit_and_changed_artifacts(self):
        with tempfile.TemporaryDirectory() as root:
            root = Path(root)
            source = root/"source.json"
            source.write_text("{}")
            path = root/"audit.json"
            data = {"status":"training_complete","training_environment_steps":6144,
                    "total_evaluation_games":112,"unique_evaluation_scenarios":16,
                    "audit_source_sha256":audit.sha(audit.__file__),
                    "artifact_sha256":{str(source):audit.sha(source)}}
            path.write_text(json.dumps(data))
            with self.assertRaisesRegex(audit.AuditError,"complete successful"):
                report.checked_audit(path)
            data["status"] = "complete"
            path.write_text(json.dumps(data))
            self.assertEqual(report.checked_audit(path)["status"],"complete")
            source.write_text('{"changed":true}')
            with self.assertRaisesRegex(audit.AuditError,"artifact changed"):
                report.checked_audit(path)

    def test_does_not_overwrite_even_with_missing_audit(self):
        with tempfile.TemporaryDirectory() as root:
            output = Path(root)/"report.md"
            output.write_text("existing")
            with self.assertRaisesRegex(audit.AuditError,"overwrite"):
                report.generate(Path(root)/"missing_audit.json",output)
            self.assertEqual(output.read_text(),"existing")


if __name__ == "__main__":
    unittest.main()
