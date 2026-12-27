"""Offline tests. No native worker, game, training or remote endpoint."""

import io
import json
import unittest
from contextlib import redirect_stdout
from copy import deepcopy
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
from unittest.mock import patch

import torch

from paper_coev.coev_v5.test_p0_p1 import ToyPolicy, _Pool
from paper_coev.config import TMP_ROOT
from paper_coev.protocol import digest, save_json

from . import run_1ab as run
from .analysis import paired_group


class SimulatedPool(_Pool):
    def __init__(self, n_envs, directory, base_seed):
        super().__init__(n_envs, directory, base_seed)
        self.procs = [SimpleNamespace(returncode=0, wait=lambda timeout: 0) for _ in range(n_envs)]


class ProtocolTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        TMP_ROOT.mkdir(parents=True, exist_ok=True)
        torch.set_num_threads(1)
        # After a real run its dev_panel.json will appear in the live inventory.
        # Offline fixtures must reproduce the inventory from before that run.
        if (run.RUN / "protocol.json").is_file():
            frozen = run.RUN
            inventory = run.Exclusions.historical
            history = patch.object(
                run.Exclusions, "historical", side_effect=lambda active=None: inventory(active or frozen)
            )
            history.start()
            cls.addClassCleanup(history.stop)

    def test_preflight_cannot_start_workers(self):
        with (
            TemporaryDirectory(dir=TMP_ROOT) as folder,
            patch.object(run, "RUN", Path(folder) / "absent"),
            patch.object(run, "LedgerEnv", side_effect=AssertionError),
            redirect_stdout(io.StringIO()) as stream,
        ):
            run.main([])
            record = json.loads(stream.getvalue())
            self.assertEqual((record["started_games"], record["planned_games"]), (0, 1200))
            self.assertEqual(len(record["weights"]), 7)
            self.assertFalse(run.RUN.exists())
            with self.assertRaisesRegex(ValueError, "missing frozen protocol"):
                run.main(["--verify"])

    def test_contrast_direction_and_interactions(self):
        def row(i, win):
            return {
                "case_id": str(i),
                "seed": i,
                "strict_restart": True,
                "initial_state_hash": digest(i),
                "opening_regime": {},
                "won": win,
                "planner_telemetry": {"segments": [], "actions_sha256": digest(win)},
            }

        results = {k: {"panel_sha256": "p", "episodes": [row(0, 0), row(1, 0)]} for k in run.ARMS}
        results["A_R3_S"]["episodes"][0] = row(0, 1)
        results["B_F00_on"]["episodes"][1] = row(1, 1)
        r = paired_group(results, [0, 1])
        self.assertEqual(r["pairs"]["version_S"]["saved"], 1)
        self.assertEqual(r["pairs"]["version_S"]["lost"], 0)
        self.assertEqual(r["interactions"]["1A"]["delta_pp"], 50)
        self.assertEqual(r["interactions"]["1B"]["delta_pp"], -50)
        self.assertEqual(r["interactions"]["1A"]["ci95_pp"], [0, 100])
        self.assertIsNone(r["pairs"]["route_off"]["ci95_pp"])
        self.assertFalse(paired_group(results, [])["pairs"])

    def test_simulated_matrix_resume_replay_and_tampering(self):
        # Reuse the in-memory wire protocol and native journal doubles from V5 P0.
        with (
            TemporaryDirectory(dir=TMP_ROOT) as folder,
            patch.object(run, "RUN", Path(folder) / "test"),
            patch.object(run, "LedgerEnv", SimulatedPool),
            patch("subprocess.Popen", side_effect=AssertionError),
            redirect_stdout(io.StringIO()),
        ):
            root = run.RUN
            manifest, panel = run.protocol()
            models = {key: ToyPolicy(1 + i % 5) for i, key in enumerate(run.WEIGHTS)}
            root.mkdir()
            # Stop exactly between the first and second arms and verify the restart boundary.
            original = run.run_arm

            def interrupt(name, *args):
                if name == "A_off_S":
                    raise InterruptedError
                return original(name, *args)

            with patch.object(run, "run_arm", interrupt), self.assertRaises(InterruptedError):
                run.process(root, manifest, panel, "execute", models)
            self.assertTrue((root / "receipts/A_off_G.json").exists())
            self.assertFalse((root / "complete.json").exists())
            with self.assertRaises(FileNotFoundError):
                run.process(root, manifest, panel, "verify")
            result = run.process(root, manifest, panel, "resume", models)
            self.assertEqual(result["games"], 1200)
            self.assertEqual(result["steps"], 4200)
            self.assertEqual(len(result["receipts"]), 10)
            self.assertEqual(result["arms"]["A_off_S"]["triggered"], 0)
            self.assertGreater(result["arms"]["A_R3_S"]["triggered"], 0)
            self.assertGreater(result["groups"]["spread_7_12_specialist"]["n"], 0)
            with (
                patch.object(run, "LedgerEnv", side_effect=AssertionError),
                patch.object(run, "load_models", side_effect=AssertionError),
            ):
                run.main(["--verify"])
            ref = run.read(root / "evals/A_off_G.json")
            other = run.read(root / "evals/A_R2_G.json")
            previous = {"A_off_G": ref}
            for key, value in (("initial_state_hash", digest("bad")), ("strict_restart", False)):
                bad = deepcopy(other)
                bad["episodes"][0][key] = value
                with self.assertRaises(ValueError):
                    run.check_arm("A_R2_G", panel, bad, previous)
            bad = deepcopy(other)
            t = next(
                e["planner_telemetry"]
                for e in bad["episodes"]
                if not e["planner_telemetry"]["option_result"]
            )
            t["actions_sha256"] = digest("unexpected")
            with self.assertRaisesRegex(ValueError, "same executed weights"):
                run.check_arm("A_R2_G", panel, bad, previous)
            t = next(
                e["planner_telemetry"]
                for e in other["episodes"]
                if e["planner_telemetry"]["option_result"]
            )
            t["prefix_sha256"] = digest("drift")
            with self.assertRaisesRegex(ValueError, "shared regroup"):
                run.check_arm("A_R2_G", panel, other, {"S": run.read(root / "evals/A_R2_S.json")})
            log = root / "native/A_off_G/worker_0.steps"
            data = log.read_bytes()
            log.write_bytes(data + b"dev_eval ")
            with self.assertRaisesRegex(RuntimeError, "unfinished"):
                run.process(root, manifest, panel, "verify")
            log.write_bytes(data)
            ref["episodes"][0]["planner_telemetry"]["segments"][0]["checkpoint_sha256"] = digest("wrong")
            save_json(root / "evals/A_off_G.json", ref)
            with self.assertRaisesRegex(ValueError, "incorrect weight"):
                run.process(root, manifest, panel, "verify")


if __name__ == "__main__":
    unittest.main()
