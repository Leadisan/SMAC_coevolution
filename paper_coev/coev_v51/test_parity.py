"""CPU replay of synthetic observation sequences against the frozen P3 runner."""

import unittest

import numpy as np
import torch

from paper_coev.coev_v5.coordinator_v5 import GENERAL, SPECIALIST
from paper_coev.coev_v5.protocol_v5 import RUNS, sha
from paper_coev.coev_v5.test_p0_p1 import observation
from paper_coev.coev_v5_loop.p3_closed_loop import P3CoordinatorRunner
from paper_coev.coev_v41.networks_v41 import load_v41_model

from .run_1ab import ARMS, load_models, make_runner

CPU = torch.device("cpu")
P3 = RUNS / "bicoskill_v5_p3_s1230"
# Resolve P3 weights independently so a transposed checkpoint in load_models is detectable.
REFERENCE = {
    "R1": "shared/regroup_r1",
    "R2": "branches/F11/regroup_r2",
    "R3": "branches/F11/regroup_r3",
    "F11": "branches/F11/combat_r2",
    "SP": "branches/F11/combat_r3",
    "F00": "branches/F00/combat_r3",
    "F10": "branches/F10/combat_r3",
}
HEAVY = ["zealot"] * 3 + ["stalker"] * 2
RARE = ["zealot"] * 3 + ["stalker", "colossus"]
BALANCED = ["zealot"] + ["stalker"] * 4
RANGED = ["stalker"] * 5


def frames(distance, team, compact, reason):
    # The clipped goal is (8, 16) in all cases. Compact and spread can have identical gate distances.
    far = (8 + distance, 16)
    opening = observation([far] * 5 if compact else [(8, 16)] * 4 + [far], team)
    ready = observation([(8, 16)] * 5, team)
    if reason == "native_terminal":
        return [opening]
    if reason == "early_contact_handover":
        contact = observation([(13, 16)] * 5, team)
        # Exactly 2/5 agents at distance 5 meet the handover threshold.
        contact[1][:2, 6] = 1
        return [opening, contact, ready]
    return [opening, ready, ready, ready]


class P3Parity(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        previous = torch.get_num_threads()
        cls.addClassCleanup(torch.set_num_threads, previous)
        torch.set_num_threads(1)
        cls.models = load_models()
        paths = {k: P3 / sub / "model_final.pt" for k, sub in REFERENCE.items()}
        cls.ref = {k: load_v41_model(path, CPU)[0] for k, path in paths.items()}
        cls.hashes = {k: sha(path) for k, path in paths.items()}

    def test_matrix(self):
        a = [(rg, "F11", routed) for rg in (None, "R2", "R3") for routed in (False, True)]
        b = [(rg, cb, False) for rg in (None, "R1") for cb in ("F00", "F10")]
        self.assertCountEqual(ARMS.values(), a + b)
        self.assertEqual(self.models.keys(), self.ref.keys())
        for model in self.models.values():
            self.assertTrue(all(p.device == CPU for p in model.parameters()))

    def test_actions_routes_and_handover(self):
        # Reuse the runners to exercise resets after successful and interrupted prefixes.
        for name, (rg, cb, routed) in ARMS.items():
            plan = {
                "regroup_on_spread": rg is not None,
                "regroup_on_compact": False,
                "regroup_max_dist": 12.0,
                "early_contact_handover": True,
                "use_specialist_on_weak": routed,
            }
            old = P3CoordinatorRunner(plan, self.ref[rg or "R1"], self.ref[cb], self.ref["SP"], 1, CPU)
            new = make_runner(name, self.models, 1)
            for distance, team, compact, reason in (
                (7, RARE, False, "success"),
                (12, HEAVY, False, "early_contact_handover"),
                (8, BALANCED, False, "native_terminal"),
                (8, RANGED, False, "early_contact_handover"),
                (6.75, HEAVY, False, None),
                (12.25, RARE, False, None),
                (8, RARE, True, None),
                (8, HEAVY, True, None),
            ):
                with self.subTest(
                    arm=name,
                    distance=distance,
                    team=team,
                    compact=compact,
                    reason=reason,
                ):
                    seq = frames(distance, team, compact, reason)
                    use_sp = routed and team != HEAVY
                    self.check_sequence(old, new, seq, distance, compact, rg, cb, use_sp, reason)

    def check_sequence(self, old, new, seq, distance, compact, rg, cb, use_sp, reason):
        o, a = seq[0]
        for runner in (old, new):
            runner.reset_envs([0], o[None], a[None])
        triggered = rg is not None and reason is not None
        self.assertEqual(old.ep_state[0]["use_sp"], use_sp)
        self.assertEqual(old.ep_state[0]["rg_task"] is not None, triggered)
        self.assertEqual(new.active[0]["task"] is not None, triggered)
        for o, a in seq:
            args = (o[None], a[None], [0])
            np.testing.assert_array_equal(old.act(*args), new.act(*args))
            torch.testing.assert_close(new.last, old.last)
            torch.testing.assert_close(new.hidden[GENERAL], old.h_cb)
            if rg:
                torch.testing.assert_close(new.hidden["regroup"], old.h_rg)
            if use_sp:
                torch.testing.assert_close(new.hidden[SPECIALIST], old.h_sp)
        for runner in (old, new):
            runner.on_terminal(0, o, a)
        ref, got = old.get_env_telemetry(0), new.get_env_telemetry(0)
        for key in ("opening_regime", "step_count", "actions_sha256"):
            self.assertEqual(got[key], ref[key])
        self.assertEqual(got["gate_distance"], distance)
        self.assertEqual(got["opening_regime"]["spawn_layout"], "compact" if compact else "spread")
        successor = SPECIALIST if use_sp else GENERAL
        self.assertEqual(got["routed_combat_skill"], successor)
        keys = {"combat": GENERAL, "specialist": SPECIALIST, "regroup": "regroup"}
        expected = {keys[k]: v for k, v in ref["skill_beats"].items() if v}
        self.assertEqual(got["skill_beats"], expected)
        weights = {"regroup": rg, GENERAL: cb, SPECIALIST: "SP"}
        for segment in got["segments"]:
            self.assertEqual(segment["checkpoint_sha256"], self.hashes[weights[segment["skill"]]])
        self.assertEqual(len(got["handovers"]), int(triggered and reason != "native_terminal"))
        if not triggered:
            self.assertIsNone(ref["option_result"])
            self.assertIsNone(got["option_result"])
            return
        result = got["option_result"]
        self.assertEqual(result["reason"], reason)
        self.assertEqual(result["reason"], ref["option_result"]["reason"])
        self.assertEqual(result["steps"], ref["option_result"]["skill_steps"])
        self.assertEqual(result["success"], reason == "success")
        self.assertEqual(result["ended_battle"], reason == "native_terminal")
        for handoff in got["handovers"]:
            self.assertEqual(handoff["step"], result["steps"])
            self.assertEqual(handoff["successor"], successor)
            self.assertEqual((handoff["hidden_norm"], handoff["last_action_norm"]), (0, 0))
