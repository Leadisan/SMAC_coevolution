"""Pure-CPU unit test suite for SMACv2 P12 (`test_smac_p12.py`)."""
from __future__ import annotations

from pathlib import Path
import sys
import numpy as np
import torch

ROOT = Path("/home/ubuntu/yunpan/RSI-STAR")
P12 = ROOT / "paper_coev/smac_p12"
for p in (str(P12), str(ROOT)):
    if p not in sys.path:
        sys.path.insert(0, p)

import core
import features
import play
import coach
import train
import audit
import blind
import score


def test_relational_dsl_fixes_18300011():
    """Verify Case 18300011 beneficiary binding: wounded ally North vs 3 healthy allies Southeast."""
    o = np.zeros((1, 5, 92), dtype=np.float32)
    av = np.ones((1, 5, 11), dtype=np.float32)
    av[:, :, 0] = 0.0
    # Agent 3 at (0.3, 0.3)
    o[0, 3, 85:92] = [1.0, 1.0, 0.3, 0.3, 0.0, 1.0, 0.0]
    A = o[0, 3, 49:85].reshape(4, 9)
    # Ally slot 0: wounded vanguard due North (rel_x=0.0, rel_y=+0.6, hp=0.4, sh=0.2 -> whp=0.6)
    A[0] = [1.0, 0.6, 0.0, 0.6, 0.4, 0.2, 0.0, 1.0, 0.0]
    # Ally slots 1..3: healthy rear teammates Southeast (rel_x=+0.5, rel_y=-0.3, hp=1.0, sh=1.0)
    for m in (1, 2, 3):
        A[m] = [1.0, 0.22, 0.5, -0.3, 1.0, 1.0, 1.0, 0.0, 0.0]
    # Enemy slot 0: Wave-1 Zealot North (rel_x=0.08, rel_y=0.62)
    # Enemy slot 3: Wave-2 Colossus East (rel_x=0.65, rel_y=0.0)
    E = o[0, 3, 4:49].reshape(5, 9)
    E[0] = [0.0, 0.63, 0.08, 0.62, 0.8, 0.5, 0.0, 1.0, 0.0]
    E[3] = [1.0, 0.65, 0.65, 0.0, 1.0, 1.0, 0.0, 0.0, 1.0]

    d, u = features.compute(o, av, np.full((1, 5), -1.0, "f"), np.array([7]))
    # Mean centroid ax is positive East (+0.375), which misled P10's 18300011 skill!
    assert float(d["ax"][0, 3, 0]) > 0.30
    # New beneficiary variables wx, wy, whp bind directly to the wounded North vanguard!
    assert abs(float(d["wx"][0, 3, 0]) - 0.0) < 1e-5
    assert abs(float(d["wy"][0, 3, 0]) - 0.6) < 1e-5
    assert abs(float(d["whp"][0, 3, 0]) - 0.6) < 1e-5
    # Enemy Colossus and splash clumping detected locally
    assert int(d["ecol"][0, 3, 0]) == 1
    assert int(d["clump"][0, 3, 0]) == 3  # 3 allies at dist 0.22 <= 0.28
    assert float(u["tcol"][0, 3, 9]) == 1.0  # action 9 = attack enemy 3 (Colossus)
    # 3 visible Stalker allies at (0.5, -0.3) are within Stalker range 0.67 of Enemy 3 at (0.65, 0.0): dist ~0.335
    assert float(u["focus"][0, 3, 9]) == 3.0
    print("OK test_relational_dsl_fixes_18300011")


def test_clean_td_separation_and_actor_hook():
    """Verify priority is rejected, zero-init w preserves exact logits, and T=1 vs T=6 hook parity holds."""
    lib = [
        dict(
            name="w1_kite",
            purpose="pull back",
            gate="lead == 1 and ecol == 0",
            features=["-approach", "atk * (2 - th - ts)"],
            reward="-0.5 * approach",
        ),
        dict(
            name="w2_colossus_dive",
            purpose="focus colossus",
            gate="ecol > 0",
            features=["atk * tcol", "0.25 * focus * atk"],
            reward="0.5 * atk * tcol",
        ),
    ]
    features.validate(lib, dict(route=[dict(name="w1_kite", scale="1.2")], revise_gate=[dict(name="w1_kite", gate="0")]))
    try:
        features.validate(lib, dict(route=[], revise_gate=[], priority=[]))
        raise AssertionError("priority should be rejected in P12 clean T/D protocol")
    except ValueError:
        pass

    dv = torch.device("cpu")
    net, _ = play.load_v41_model(core.ck(core.SEEDS[0]), dv)
    net.eval()
    T, B = 6, 5
    x = torch.randn(T, B, 92 + 11)
    # Build valid actor input via net.build_actor_input
    obs = torch.rand(T * B, 92)
    last = torch.zeros(T * B, 11)
    x = net.build_actor_input(obs, last, None).reshape(T, B, -1)
    u = torch.randn(T, B, 11, features.dim(lib))
    av = torch.ones(T, B, 11)
    av[..., 0] = 0.0
    geo = torch.randn(T, B, 8)
    h0 = torch.zeros(1, B, net.hidden_dim)

    w_zero = torch.zeros(core.CTX_DIM, features.dim(lib))
    l_base, _ = net._encode_actor(x, h0, None)
    l_zero, _ = play.actor(net, w_zero, x, u, av, h0, geo=geo)
    assert (l_base.masked_fill(av < 0.5, -1e9) - l_zero).abs().max().item() < 1e-6

    w_rand = torch.randn(core.CTX_DIM, features.dim(lib)) * 0.4
    l_seq, h_seq = play.actor(net, w_rand, x, u, av, h0, geo=geo)
    steps = []
    ht = h0
    for t in range(T):
        lt, ht = play.actor(net, w_rand, x[t : t + 1], u[t : t + 1], av[t : t + 1], ht, geo=geo[t : t + 1])
        steps.append(lt)
    l_step = torch.cat(steps, dim=0)
    assert (l_seq - l_step).abs().max().item() < 1e-4
    assert (h_seq - ht).abs().max().item() < 1e-4
    print("OK test_clean_td_separation_and_actor_hook")


def test_panels_and_schemas_disjoint():
    s_dev = set(range(core.DEVFIRST, core.DEVFIRST + core.DEV))
    s_id = set(range(core.IDFIRST, core.IDFIRST + core.TEST))
    s_ood = set(range(core.SHIFT, core.SHIFT + core.OOD))
    s_cal = set(range(24000000, 24001000))
    assert not (s_dev & s_id) and not (s_dev & s_ood) and not (s_id & s_ood)
    assert not ((s_dev | s_id | s_ood) & s_cal)
    assert min(core.DEVFIRST, core.IDFIRST, core.SHIFT) >= 25000000  # strictly disjoint from P7-P11 (< 24M)
    for r in (1, 2, 3):
        sch = coach.schema_for(r)
        assert ("invent" in sch["properties"]) == (r in (1, 2))
        assert ("revise_gate" in sch["properties"]) == (r in (2, 3))
        assert "priority" not in sch["properties"]
    # Verify decision() for non-plan arms (ppo, ippo, 00 r>1, 01 r==3) never touches disk plans
    prev_dummy = dict(bank=[dict(name="sk1", purpose="p", gate="1", features=["dx"], reward="0")], tactics=features.blank())
    for a in ("ppo", "ippo"):
        for r in (1, 2, 3):
            assert not core.needs_plan(a, r)
            b_out, t_out = features.decision(core.SEEDS[0], a, r, prev_dummy)
            assert b_out == [] and t_out == features.blank()
    assert not core.needs_plan("00", 2) and not core.needs_plan("00", 3)
    assert not core.needs_plan("01", 3)
    b01, t01 = features.decision(core.SEEDS[0], "01", 3, prev_dummy)
    assert len(b01) == 1 and t01 == features.blank()
    print("OK test_panels_and_schemas_disjoint")


if __name__ == "__main__":
    test_relational_dsl_fixes_18300011()
    test_clean_td_separation_and_actor_hook()
    test_panels_and_schemas_disjoint()
    print("ALL 3/3 P12 UNIT TESTS PASSED")
