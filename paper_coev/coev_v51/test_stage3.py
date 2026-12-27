"""Pure-CPU unit tests for V5.1 Stage 3: contract schemas, non-LLM heuristic, and Role-A-only PPO gradient masking."""

from __future__ import annotations

import unittest

import torch
import torch.nn.functional as F
from jsonschema import Draft202012Validator

from paper_coev.coev_v41.networks_v41 import load_v41_model
from paper_coev.coev_v51.stage2_multirole import DEFAULT_WEIGHTS
from paper_coev.coev_v51.stage3_downward_fork import (
    build_non_llm_heuristic_contract,
    default_old_contract,
    downward_contract_schema,
    roster_bucket_of_team,
    role_assignments,
)


class TestStage3DownwardFork(unittest.TestCase):
    def test_planner_and_probe_are_distinct(self):
        none = dict.fromkeys(("balanced", "ranged_only", "melee_heavy"), "none")
        plans = {"llm_P_old": none, "llm_P_new": none}
        roles = role_assignments(plans)
        self.assertEqual(roles["old"]["source"], "diagnostic_probe")
        self.assertEqual(roles["new"]["planner"], none)
        self.assertEqual(roles["new"]["evaluated"]["balanced"], "peel_b0")
        self.assertEqual(roles["old"]["evaluated"]["balanced"], "peel_b1")
        plans["llm_P_new"] = dict(none, balanced="peel_b1")
        selected = role_assignments(plans)["new"]
        self.assertEqual(selected["source"], "stage2_llm")
        self.assertEqual(selected["planner"], selected["evaluated"])
        with self.assertRaises(ValueError):
            role_assignments(dict(plans, llm_P_new={}))

    def test_contracts_validate_schema(self):
        v = Draft202012Validator(downward_contract_schema())
        v.validate(default_old_contract())
        fake_card = {
            "by_roster": {
                "melee_heavy": {"peel_b0": {"win_rate": 0.85}},
                "balanced": {"peel_b0": {"win_rate": 0.62}},
                "ranged_only": {"peel_b0": {"win_rate": 0.45}},
            }
        }
        c = build_non_llm_heuristic_contract(fake_card, "peel_b0")
        v.validate(c)
        self.assertGreater(c["prob_ranged_only"], c["prob_melee_heavy"])

    def test_roster_bucket_classification(self):
        self.assertEqual(roster_bucket_of_team(["zealot", "zealot", "zealot", "stalker", "stalker"]), "melee_heavy")
        self.assertEqual(roster_bucket_of_team(["zealot", "stalker", "stalker", "stalker", "colossus"]), "balanced")
        self.assertEqual(roster_bucket_of_team(["stalker", "stalker", "stalker", "stalker", "colossus"]), "ranged_only")

    def test_evaluate_sequence_role_a_masked_backward(self):
        """Verify end-to-end batched Role-A-masked forward & backward pass on real P2 peel model."""
        m, _ = load_v41_model(DEFAULT_WEIGHTS["peel_A_old"], torch.device("cpu"))
        m.train()
        T, B, n_a, n_act = 4, 10, 5, 11
        obs = torch.zeros(T, B, m.obs_dim)
        st = torch.zeros(T, B, m.state_dim)
        av = torch.ones(T, B, n_act)
        la = torch.zeros(T, B, n_act)
        ids = torch.eye(n_a).repeat(2, 1).unsqueeze(0).expand(T, B, n_a)
        act = torch.zeros(T, B, dtype=torch.long)
        ha = torch.zeros(1, B, m.hidden_dim)
        hc = torch.zeros(1, B, m.hidden_dim)
        mask = torch.ones(T, B, 1)
        mask[2, :5, 0] = 0.0  # trigger actual mask multiplication branch in _encode_actor/_encode_critic!
        pm = torch.zeros(T, B)
        pm[:, 0] = 1.0  # Only agent 0 (Role A) receives gradient!
        pm[:, 5] = 1.0
        lp, ent, val, logits = m.evaluate_sequence(obs, st, av, la, ids, act, ha, hc, mask)
        loss = -((lp + 0.01 * ent) * pm).sum() / pm.sum() + ((val**2) * pm).sum() / pm.sum()
        loss.backward()
        self.assertTrue(torch.isfinite(loss))
        self.assertTrue(any(p.grad is not None and p.grad.abs().sum().item() > 0 for p in m.actor_parameters()))


if __name__ == "__main__":
    unittest.main()
