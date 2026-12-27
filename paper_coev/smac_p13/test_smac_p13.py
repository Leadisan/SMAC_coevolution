"""Pure-CPU unit tests verifying SMACv2 P13 geometry, DSL, matched capacity, T/D decoupling, and DAG."""
import sys
from collections import Counter
from pathlib import Path
import tempfile
import numpy as np

sys.path.insert(0, "/home/ubuntu/yunpan/RSI-STAR")
sys.path.insert(0, "/home/ubuntu/yunpan/RSI-STAR/paper_coev/smac_p13")

import core
import features
import play
import coach
import train
import audit
import blind
import score


def test_panel_balance_and_geometry():
    for name, base, n, exp_shift in [
        ("dev", core.DEVFIRST, core.DEV, False),
        ("id", core.IDFIRST, core.TEST, False),
        ("ood", core.SHIFT, core.OOD, True),
    ]:
        assert base % 16 == 0 and n % 16 == 0 and n % core.N == 0
        cases = [core.panel(base + i) for i in range(n)]
        for c in cases:
            core.check_panel_geometry(c)
            assert c["meta"]["shift"] == exp_shift
        counts = Counter(c["meta"]["cell"] for c in cases)
        assert len(counts) == 16 and set(counts.values()) == {n // 16}, (name, counts)
    # Verify exact seed disjointness vs next_smac 38M/40M and P7-P12 < 30M
    assert core.DEVFIRST >= 41000000 and core.IDFIRST > core.DEVFIRST + core.DEV
    assert core.SHIFT > core.IDFIRST + core.TEST
    print("[PASS] panel balance, geometry, and 3s2z OOD shift")


def test_local_dsl_and_matched_capacity():
    o = np.zeros((2, 5, 92), "f")
    # Set 1 visible enemy at slot 2 with hp=0.6, sh=0.2, dx=+0.3, dy=0.0
    E = o[:, :, 4:49].reshape(2, 5, 5, 9)
    E[:, :, 2, 1] = 0.3   # dist
    E[:, :, 2, 2] = 0.3   # rel x
    E[:, :, 2, 3] = 0.0   # rel y
    E[:, :, 2, 4] = 0.6   # hp
    E[:, :, 2, 5] = 0.2   # sh
    E[:, :, 2, 6] = 1.0   # stalker
    # Set ally 0 visible at dx=-0.2, dy=0.0, hp=0.3, sh=0.0, stalker
    A = o[:, :, 49:85].reshape(2, 5, 4, 9)
    A[:, :, 0, 0] = 1.0
    A[:, :, 0, 1] = 0.2
    A[:, :, 0, 2] = -0.2
    A[:, :, 0, 4] = 0.3
    A[:, :, 0, 6] = 1.0
    o[:, :, 85] = 1.0
    o[:, :, 89] = 1.0  # stalker

    av = np.ones((2, 5, 11), "f")
    av[:, :, 0] = 0.0
    prev = np.full((2, 5), 8.0, "f")  # attacked enemy slot 2 (action 6+2=8)
    d, u = features.compute(o, av, prev, np.array([5, 6]))
    assert np.all(d["prev_tgt_vis"] == 1.0), d["prev_tgt_vis"]
    assert np.all(u["same_prev"][:, :, 8] == 1.0) and np.all(u["same_prev"][:, :, 7] == 0.0)
    assert np.all(d["clump"] == 1.0)
    assert np.allclose(d["whp"], 0.3)
    assert np.all(u["focus"][:, :, 8] == 1.0)

    # Reject priority in T
    good_skill = dict(
        name="s1",
        purpose="test skill",
        gate="lead == 1 and foes > 0",
        features=["atk * same_prev", "atk * focus", "approach * (1 - atk)", "dx * (1 - atk)"],
        reward="atk * same_prev",
    )
    features.validate([good_skill], features.blank())
    try:
        features.validate([good_skill], dict(route=[], revise_gate=[], priority=[dict(when="1", score="atk")]))
        raise AssertionError("priority should be rejected")
    except ValueError:
        pass
    # Reject wrong feature count (!= 4)
    bad_skill = dict(good_skill, features=["atk", "dx"])
    try:
        features.extend([], dict(invent=[bad_skill]))
        raise AssertionError("feature count != 4 should be rejected")
    except ValueError:
        pass
    print("[PASS] local relational DSL (prev_tgt_vis, same_prev, focus, clump), matched capacity, pure T")


def test_cross_exchange_and_dag():
    assert len(core.SEEDS) == 12
    assert len(core.calls()) == 6
    t_list = list(core.tasks())
    assert len(t_list) == 16, (len(t_list), t_list)  # 2 R1 + 8 R2 + 6 R3
    # Verify FO/OF require both joint2 and open2 and produce cross-swapped T & D
    assert core.required_plans("FO", 2) == ["joint2", "open2"]
    assert core.required_plans("OF", 2) == ["joint2", "open2"]
    cfg = audit.config()
    assert set(cfg["id"].keys()) == {"base", "ppo", "00", "01", "10", "11", "open", "FF2", "FO2", "OF2", "OO2", "noT", "noD", "neither"}
    assert set(cfg["ood"].keys()) == {"base", "ppo", "00", "01", "10", "11", "open", "FF2", "FO2", "OF2", "OO2"}

    # Verify prompt includes verbatim exploration.txt
    assert "Use this round to test a team decision." in coach.PROMPT
    assert coach.PROVIDER == "codex" and coach.MODEL == "gpt-6.3-astra" and coach.EFFORT == "high"
    # Verify checkpoints exist for all 12 seeds
    for s in core.SEEDS:
        assert core.ck(s).exists(), core.ck(s)
    print("[PASS] DAG, cross-exchange config, verbatim exploration.txt, checkpoints")


if __name__ == "__main__":
    test_panel_balance_and_geometry()
    test_local_dsl_and_matched_capacity()
    test_cross_exchange_and_dag()
    print("ALL P13 UNIT TESTS PASSED")
