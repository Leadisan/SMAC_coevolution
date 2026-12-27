"""Pure-CPU unit tests for BiCoSkill SMACv2 Round 8 (`smac_p8`)."""
from __future__ import annotations

import sys
import unittest
from pathlib import Path

import numpy as np
import torch

S_DIR = str(Path(__file__).resolve().parent)
if S_DIR not in sys.path:
    sys.path.insert(0, S_DIR)

import core as c8
import features as f8
import play as p8
from paper_coev.coev_v41.networks_v41 import EntityTransformerV41ActorCritic


class TestSmacP8(unittest.TestCase):
    def test_actor_hook_gru_parity_and_zero_init(self) -> None:
        torch.manual_seed(0)
        net = EntityTransformerV41ActorCritic(92, 130, 11, 5, race="protoss").eval()
        T, B = 6, 5
        obs_t = torch.randn(T, B, 92)
        last_t = torch.zeros(T, B, 11)
        x = net.build_actor_input(obs_t, last_t, None)
        av = torch.ones(T, B, 11)
        av[:, :, 0] = 0.0
        geo = torch.randn(T, B, 6)
        u_empty = torch.zeros(T, B, 11, 1)
        w_empty = torch.zeros(c8.CTX_DIM, 0)
        w_zero = torch.zeros(c8.CTX_DIM, 3)
        u_feat = torch.randn(T, B, 11, 4)
        u_feat[..., -1] = 0.0  # zero priority column so zero-init w == empty w exactly
        h0 = torch.zeros(1, B, net.hidden_dim)

        with torch.no_grad():
            l_base, h_base = p8.actor(net, w_empty, x, u_empty, av, h0, geo=geo)
            l_z, h_z, contrib = p8.actor(net, w_zero, x, u_feat, av, h0, geo=geo, return_skill_logits=True)
            self.assertEqual(float((l_base - l_z).abs().max().item()), 0.0)
            self.assertEqual(float((h_base - h_z).abs().max().item()), 0.0)
            self.assertEqual(tuple(contrib.shape), (T, B, 11, 3))

            # Verify T=1 step-by-step vs T=6 sequence parity with non-zero contextual w!
            w_nz = torch.randn(c8.CTX_DIM, 3) * 0.25
            l_seq, h_seq = p8.actor(net, w_nz, x, u_feat, av, h0, geo=geo)
            h_cur = h0.clone()
            outs = []
            for t in range(T):
                lt, h_cur = p8.actor(net, w_nz, x[t : t + 1], u_feat[t : t + 1], av[t : t + 1], h_cur, geo=geo[t : t + 1])
                outs.append(lt)
            l_step = torch.cat(outs, dim=0)
            self.assertLess(float((l_seq - l_step).abs().max().item()), 1e-4)
            self.assertLess(float((h_seq - h_cur).abs().max().item()), 1e-4)

    def test_revise_gate_priority_clip_and_compact_cap(self) -> None:
        lib = [
            dict(name="Withdraw", purpose="p", gate="lead and t<8", features=["dx", "-atk"], reward="0"),
        ]
        tac = dict(
            route=[dict(name="Withdraw", scale="1.5")],
            revise_gate=[dict(name="Withdraw", gate="0")],
            priority=[dict(when="1", score="3.0*(a==5)")],
        )
        f8.validate(lib, tac)
        o = np.zeros((2, 5, 92), "f")
        o[:, :, 87] = 0.5
        av = np.ones((2, 5, 11), "f")
        av[:, :, 0] = 0.0
        b, rew, ev, geo = f8.signals(lib, o, av, np.full((2, 5), -1.0, "f"), np.zeros(2, int), np.ones((2, 5)), tac)
        self.assertEqual(geo.shape, (2, 5, 6))
        # Priority strictly clipped to [-0.85, +0.85]
        self.assertLessEqual(float(b[..., -1].max()), 0.8501)
        self.assertGreaterEqual(float(b[..., -1].min()), -0.8501)
        # revise_gate='0' completely silences skill gate and features
        self.assertEqual(int(ev[0][..., 0].sum()), 0)
        self.assertEqual(float(np.abs(b[..., :2]).max()), 0.0)

        # Exceeding 4 features rejected cleanly
        with self.assertRaises(ValueError):
            f8.extend([], dict(invent=[dict(name="TooBig", purpose="p", gate="1", features=["dx", "dy", "atk", "-dx", "-dy"], reward="0")]))

    def test_disjoint_panels_from_p7(self) -> None:
        p8_ids = {c8.DEVFIRST + i for i in range(c8.DEV)} | {c8.IDFIRST + i for i in range(c8.TEST)} | {c8.SHIFT + i for i in range(c8.OOD)}
        p7_ids = {7110000 + i for i in range(16)} | {7210000 + i for i in range(80)} | {7310000 + i for i in range(40)}
        self.assertEqual(len(p8_ids & p7_ids), 0)
        self.assertEqual(len(p8_ids), c8.DEV + c8.TEST + c8.OOD)
        # Verify panel geometry generation works for all 4 strata in DEV
        for k in (c8.DEVFIRST, c8.DEVFIRST + 1, c8.DEVFIRST + 2, c8.DEVFIRST + 3):
            sp = c8.panel(k)
            self.assertEqual(len(sp["ally_team"]), 5)
            self.assertEqual(len(sp["enemy_team"]), 5)


if __name__ == "__main__":
    unittest.main()
