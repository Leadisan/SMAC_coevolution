"""Pure CPU unit tests for BiCoSkill V5.3 (ZERO SC2, ZERO LLM calls)."""
from __future__ import annotations

import json
import tempfile
import unittest
from pathlib import Path

import numpy as np
import torch
from jsonschema import Draft202012Validator, ValidationError

from paper_coev.coev_v41.networks_v41 import EntityTransformerV41ActorCritic
from paper_coev.coev_v5.protocol_v5 import FROZEN, sha
from paper_coev.coev_v53 import study_v53 as s53


def _make_fake_dev(outcomes_by_ver, cells):
    out = {}
    for v, outs in outcomes_by_ver.items():
        eps = []
        for i, (w, c) in enumerate(zip(outs, cells)):
            layout, comp = c.split("_")
            eps.append(
                dict(
                    ep_idx=i,
                    case_id=f"c{i:03d}",
                    seed=100 + i,
                    won=bool(w),
                    opening_regime=dict(
                        spawn_layout=layout,
                        melee_count=4 if comp == "melee" else 1,
                        has_rare=(i % 3 == 0),
                    ),
                )
            )
        out[v] = dict(
            wins=int(sum(outs)),
            n=len(outs),
            win_rate=float(sum(outs)) / len(outs),
            outcomes=[int(x) for x in outs],
            episodes=eps,
        )
    return out


class TestV53CPU(unittest.TestCase):
    def test_01_frozen_checksums_and_inputs_intact(self):
        for f, h in FROZEN.items():
            self.assertEqual(sha(f), h, f"Frozen file drifted: {f}")
        hashes = s53.check_inputs()
        self.assertGreaterEqual(len(hashes), 10)

    def test_02_budget_schedule_exact_and_monotonic_decay(self):
        self.assertEqual(s53.SHARED_C1_STEPS + 2 * s53.ROUND_STEPS, 417_224)
        self.assertEqual(s53.SHARED_C1_STEPS + 6 * s53.ROUND_STEPS, 1_007_048)
        lrs = [s53.ROUNDS[r]["actor_lr"] for r in range(2, 8)]
        ents = [s53.ROUNDS[r]["ent_start"] for r in range(2, 8)]
        self.assertEqual(lrs, sorted(lrs, reverse=True))
        self.assertEqual(ents, sorted(ents, reverse=True))
        self.assertEqual(len({s53.ROUNDS[r]["seed"] for r in range(2, 8)}), 6)

    def test_03_spec_matches_domain_all_strata(self):
        sp_spread_bal_rare = dict(
            ally_start_positions=[[0.0, 0.0], [10.0, 0.0], [1.0, 1.0], [2.0, 1.0], [3.0, 1.0]],
            ally_team=["zealot", "stalker", "stalker", "stalker", "colossus"],
        )
        self.assertTrue(s53.spec_matches_domain(sp_spread_bal_rare, "all"))
        self.assertTrue(s53.spec_matches_domain(sp_spread_bal_rare, "spread"))
        self.assertTrue(s53.spec_matches_domain(sp_spread_bal_rare, "balanced"))
        self.assertTrue(s53.spec_matches_domain(sp_spread_bal_rare, "spread_balanced"))
        self.assertTrue(s53.spec_matches_domain(sp_spread_bal_rare, "with_rare"))
        self.assertFalse(s53.spec_matches_domain(sp_spread_bal_rare, "compact"))
        self.assertFalse(s53.spec_matches_domain(sp_spread_bal_rare, "melee"))
        self.assertFalse(s53.spec_matches_domain(sp_spread_bal_rare, "no_rare"))

        sp_compact_melee = dict(
            ally_start_positions=[[15.0, 15.0], [16.0, 15.0], [15.5, 16.0], [16.0, 16.0], [15.0, 16.0]],
            ally_team=["zealot", "zealot", "zealot", "stalker", "stalker"],
        )
        self.assertTrue(s53.spec_matches_domain(sp_compact_melee, "compact"))
        self.assertTrue(s53.spec_matches_domain(sp_compact_melee, "melee"))
        self.assertTrue(s53.spec_matches_domain(sp_compact_melee, "compact_melee"))
        self.assertTrue(s53.spec_matches_domain(sp_compact_melee, "no_rare"))
        self.assertFalse(s53.spec_matches_domain(sp_compact_melee, "spread"))

    def test_04_contract_and_route_schemas(self):
        cs = s53.contract_schema(["v1", "v2", "v3"])
        v = Draft202012Validator(cs)
        v.validate(
            dict(
                need="Improve spread_balanced win rate",
                init_from="v2",
                domain="spread_balanced",
                focused_workers=16,
                expected_team_change="Higher spread_balanced wins while keeping v2 on compact",
            )
        )
        with self.assertRaises(ValidationError):
            v.validate(
                dict(
                    need="bad parent",
                    init_from="v4",
                    domain="spread",
                    focused_workers=12,
                    expected_team_change="invalid",
                )
            )
        rs = s53.route_schema(["v1", "v2"])
        Draft202012Validator(rs).validate(
            dict(
                rationale="v2 dominates spread cells",
                route=dict(
                    compact_balanced="v1",
                    compact_melee="v1",
                    spread_balanced="v2",
                    spread_melee="v2",
                ),
            )
        )

    def test_05_shrinkage_router_and_heuristic_selector(self):
        # 40 episodes: 10 per cell
        cells = (
            ["compact_balanced"] * 10
            + ["compact_melee"] * 10
            + ["spread_balanced"] * 10
            + ["spread_melee"] * 10
        )
        # v1 strong on compact, weak on spread; v2 strong on spread, weak on compact
        v1 = [1] * 9 + [0] + [1] * 9 + [0] + [1] * 2 + [0] * 8 + [1] * 4 + [0] * 6
        v2 = [1] * 3 + [0] * 7 + [1] * 4 + [0] * 6 + [1] * 9 + [0] + [1] * 8 + [0] * 2
        dev = _make_fake_dev({"v1": v1, "v2": v2}, cells)
        rt = s53.shrink_route(dev, prior_m=10.0)
        self.assertEqual(rt["compact_balanced"], "v1")
        self.assertEqual(rt["compact_melee"], "v1")
        self.assertEqual(rt["spread_balanced"], "v2")
        self.assertEqual(rt["spread_melee"], "v2")
        rw, rn = s53.dev_routed_wins(dev, rt)
        self.assertEqual((rw, rn), (35, 40))

        # Worst remaining cell under rt is spread_melee (2 losses vs 1 loss in others)
        ch = s53.heuristic_choose_contract(3, dev, rt)
        self.assertEqual(ch["domain"], "spread_melee")
        self.assertEqual(ch["init_from"], "v2")
        self.assertEqual(ch["focused_workers"], 12)

        card = s53.build_capability_card(dev, route=rt, include_rare=True)
        self.assertIn("with_rare", card["by_group"])
        self.assertIn("deployed", card["by_group"]["all"]["controllers"])
        self.assertEqual(card["by_group"]["all"]["controllers"]["deployed"]["wins"], 35)

    def test_06_multi_skill_runner_5v5_and_zeroshot_6v6(self):
        # Load real C1 and BC checkpoints and test MultiSkillRouteRunner on synthetic 5v5 and 6v6 obs
        m1 = s53.load_model(s53.C1, s53.CPU)
        m2 = s53.load_model(s53.BC_CKPT, s53.CPU)
        models = {"h1": m1, "h2": m2}
        assignment = {
            "compact_balanced": "h1",
            "compact_melee": "h1",
            "spread_balanced": "h2",
            "spread_melee": "h2",
        }
        runner = s53.MultiSkillRouteRunner(assignment, models, n_envs=2, device=s53.CPU)

        # Synthetic 5v5 (obs_dim=92, n_act=11)
        obs5 = np.zeros((2, 5, 92), dtype=np.float32)
        avail5 = np.ones((2, 5, 11), dtype=np.float32)
        runner.reset_envs([0, 1], obs5, avail5)
        acts5 = runner.act(obs5, avail5, [0, 1], deterministic=True)
        self.assertEqual(acts5.shape, (2, 5))
        t0 = runner.get_env_telemetry(0)
        self.assertIn(t0["selected_sha256"], ("h1", "h2"))
        self.assertIn(t0["opening_cell"], s53.CELLS)

        # Zero-shot 6v6 (Protoss 6v6 obs_dim = 4 + 6*9 + 5*9 + 7 = 110, n_act=12)
        obs6 = np.zeros((2, 6, 110), dtype=np.float32)
        avail6 = np.ones((2, 6, 12), dtype=np.float32)
        runner.reset_envs([0, 1], obs6, avail6)
        acts6 = runner.act(obs6, avail6, [0, 1], deterministic=True)
        self.assertEqual(acts6.shape, (2, 6))


if __name__ == "__main__":
    unittest.main()
