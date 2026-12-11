"""Synthetic audit fixtures exercise tampering and comparison failure modes."""
from __future__ import annotations

import copy
import json
from pathlib import Path
import tempfile
import unittest

from hierarchical_coevolution.audit import audit_runs, digest, exact_binomial_interval, paired_difference_interval


def write(path, value):
    Path(path).write_text(json.dumps(value), encoding="utf-8")


def fixture(path, *, arm="A", wins=(True, False), changed_action=False, method="adaptive-skill"):
    path.mkdir()
    (path / "replays").mkdir()
    env_args = {"step_mul": 8, "capability_config": {"n_units": 1, "n_enemies": 1}}
    scenarios = []
    for i in range(2):
        config = {"fixture": i}
        scenarios.append({"index": i, "sc2_seed": 411000 + i, "episode_config": config, "sha256": digest(config)})
    manifest = {"version": 1, "seed": 411000, "env_args": env_args, "episodes": scenarios}
    manifest["sha256"] = digest(manifest)
    plan_hash = None if arm == "plain" else digest({"arm": arm})
    run = {"method": method, "manifest_sha256": manifest["sha256"], "env_args": env_args,
           "source_hashes": {"fixture.py": "frozen"}, "skill_source_hashes": {"skill.py": "frozen"},
           "versions": {"fixture": "1"}, "skill_parameters": {"max_steps": 4},
           "coevolution": {"arm": arm, "split": "smoke", "protocol_sha256": "protocol",
                           "plan_sha256": plan_hash, "execution_source_hashes": {"runtime.py": "frozen"}}}
    episodes, events = [], []
    for ep, won in enumerate(wins, 1):
        scenario = scenarios[ep - 1]
        row = {"episode": ep, "scenario_sha256": scenario["sha256"], "initial_state_sha256": "initial-" + str(ep),
               "outcome": "win" if won else "loss", "steps": 2, "reward": float(won), "info": {"battle_won": won}}
        events.append({"event": "episode_started", "episode": ep, "scenario_sha256": row["scenario_sha256"],
                       "initial_state_sha256": row["initial_state_sha256"], "game_loop": 2})
        for t in range(2):
            loop = 2 + 8 * t
            action = 2 if changed_action and t == 1 else 1
            payload = {"state": {"game_loop": loop}, "questions": {"u0": {"criteria": {"1": "stop", "2": "move"}}}}
            decision = {"event": "skill_step", "episode": ep, "step": t, "skill": "adaptive_focus_fire"}
            if arm != "plain":
                decision["coevolution"] = {"decision_boundary": t == 0, "choice": "adaptive_balanced",
                                            "selected_skill": "adaptive_focus_fire", "posture": "balanced",
                                            "features": {"alive": 1}, "rule_index": 0, "plan_sha256": plan_hash,
                                            "online_llm_calls": 0}
            events += [{"event": "skill_observation", "episode": ep, "step": t, "payload": payload}, decision,
                       {"event": "step", "episode": ep, "step": t + 1, "game_loop": loop, "actions": [action],
                        "reward": float(won) if t == 1 else 0.0, "terminated": t == 1,
                        "feedback": {"from_game_loop": loop, "to_game_loop": loop + 8, "response_mapping": "exact",
                                     "actors": {"u0": {"requested_action_id": str(action), "submission": "accepted", "observation_errors": []}},
                                     "unmatched_observation_errors": []}}]
        events.append({"event": "episode_completed", **row})
        episodes.append(row)
        (path / "replays" / f"episode-{ep:04d}.SC2Replay").write_bytes(b"synthetic fixture; not real SC2 evidence")
    summary = {"status": "complete", "error": None, "completed_episodes": 2, "expected_episodes": 2,
               "manifest_sha256": manifest["sha256"], "outcomes": {"win": sum(wins), "loss": 2 - sum(wins), "draw": 0, "timeout": 0},
               "win_rate": sum(wins) / 2}
    for name, value in (("run", run), ("summary", summary), ("manifest", manifest), ("episodes", episodes)):
        write(path / (name + ".json"), value)
    (path / "events.jsonl").write_text("".join(json.dumps(event) + "\n" for event in events), encoding="utf-8")
    return path


def change_json(path, transform):
    data = json.loads(path.read_text())
    transform(data)
    write(path, data)


def change_events(path, transform):
    data = [json.loads(line) for line in path.read_text().splitlines()]
    transform(data)
    path.write_text("".join(json.dumps(event) + "\n" for event in data), encoding="utf-8")


class AuditTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.root = Path(self.temp.name)

    def tearDown(self):
        self.temp.cleanup()

    def test_identity_checks_actual_traces_not_method_or_telemetry(self):
        plain = fixture(self.root / "plain", arm="plain", method="different-method-name")
        a = fixture(self.root / "A")
        result = audit_runs({"plain": plain, "A": a}, identity=True)
        self.assertEqual(result["status"], "complete")
        self.assertTrue(result["comparisons"]["plain__vs__A"]["identity_passed"])
        self.assertEqual(result["runs"]["A"]["decision_boundaries"], 2)

    def test_changed_actions_and_win_flip_are_retained(self):
        a = fixture(self.root / "A")
        b = fixture(self.root / "B", arm="B", wins=(True, True), changed_action=True)
        result = audit_runs({"A": a, "B": b})
        self.assertEqual(result["status"], "complete")
        pair = result["comparisons"]["A__vs__B"]
        self.assertEqual(pair["gained_wins"], 1)
        self.assertEqual(pair["lost_wins"], 0)
        self.assertEqual(pair["games_with_action_difference"], 2)
        self.assertEqual(pair["pairs"][0]["first_action_difference"], 1)

    def test_identity_rejects_changed_actions(self):
        a = fixture(self.root / "A")
        b = fixture(self.root / "B", arm="B", changed_action=True)
        self.assertEqual(audit_runs({"A": a, "B": b}, identity=True)["status"], "failed")

    def test_initial_state_mismatch_is_not_a_valid_pair(self):
        a = fixture(self.root / "A")
        b = fixture(self.root / "B", arm="B")
        change_json(b / "episodes.json", lambda d: d[0].update(initial_state_sha256="different"))
        def edit(rows):
            for row in rows:
                if row.get("episode") == 1 and row["event"] in ("episode_started", "episode_completed"):
                    row["initial_state_sha256"] = "different"
        change_events(b / "events.jsonl", edit)
        result = audit_runs({"A": a, "B": b})
        self.assertEqual(result["status"], "failed")
        self.assertIn("initial identity mismatch", result["errors"][0]["message"])

    def test_duplicate_step_cannot_inflate_execution(self):
        a = fixture(self.root / "A")
        change_events(a / "events.jsonl", lambda rows: rows.append(copy.deepcopy(next(r for r in rows if r["event"] == "step"))))
        result = audit_runs({"A": a})
        self.assertEqual(result["status"], "failed")
        self.assertIn("duplicate step", result["errors"][0]["message"])

    def test_plan_mismatch_and_manifest_tampering_rejected(self):
        a = fixture(self.root / "A")
        change_events(a / "events.jsonl", lambda rows: next(r for r in rows if r["event"] == "skill_step")["coevolution"].update(plan_sha256="wrong"))
        self.assertEqual(audit_runs({"A": a})["status"], "failed")
        b = fixture(self.root / "B", arm="B")
        change_json(b / "manifest.json", lambda d: d["episodes"][0].update(sc2_seed=0))
        self.assertEqual(audit_runs({"B": b})["status"], "failed")

    def test_rejected_command_remains_in_denominator_and_is_flagged(self):
        a = fixture(self.root / "A")
        change_events(a / "events.jsonl", lambda rows: next(r for r in rows if r["event"] == "step")["feedback"]["actors"]["u0"].update(submission="rejected"))
        result = audit_runs({"A": a})
        self.assertEqual(result["status"], "complete")
        self.assertEqual(result["runs"]["A"]["games"], 2)
        self.assertFalse(result["runs"]["A"]["command_acceptance_passed"])

    def test_incomplete_replay_and_failed_run_rejected(self):
        a = fixture(self.root / "A")
        (a / "replays" / "episode-0001.SC2Replay").unlink()
        self.assertEqual(audit_runs({"A": a})["status"], "failed")
        b = fixture(self.root / "B", arm="B")
        change_json(b / "summary.json", lambda d: d.update(status="failed", error="model call failed"))
        self.assertEqual(audit_runs({"B": b})["status"], "failed")

    def test_no_discordance_interval_does_not_claim_equivalence(self):
        interval = paired_difference_interval(0, 0, 16)
        self.assertLess(interval[0], 0)
        self.assertGreater(interval[1], 0)
        single = exact_binomial_interval(0, 10)
        self.assertAlmostEqual(single[1], 1 - 0.025 ** 0.1)


if __name__ == "__main__":
    unittest.main()
