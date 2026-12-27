"""Core constants, 1+2+2 staged-contact 2s3z mirror panel generator, and DAG spec for SMACv2 P13.

Addresses all three post-P9_exchange improvements:
  1. New 1+2+2 staged-contact 2s3z mirror geometry (16 balanced cells, native SC2 physics at t=0,
     zero scripted summoning/unlocks) + 3s2z compositional OOD shift.
  2. Strict matched skill & feature capacity (exact 2 skills x 4 features per invention round)
     paired with the contrastive exploration prompt (`next_smac/exploration.txt`).
  3. Pure T/D separation: T = (revise_gate, route) ONLY (zero hand-coded `priority` bias),
     plus zero-extra-LLM-call Round-2 cross-exchange (`112=FF2, FO2, OF2, open2=OO2`) AND full
     3-round factorial (`00, 01, 10, 11, open, ppo`).
"""
from pathlib import Path
import hashlib
import json
import numpy as np
import os
import sys
import time

S = Path(__file__).resolve().parent
Z = S.parent / "runs/smac_p13"

# 12 balanced seeds across 3 independent bc_20k base checkpoints (4 x [8100, 8200, 8300])
SEEDS = list(range(33101, 33113))
ARMS = ["00", "01", "10", "11", "open", "FO", "OF", "ppo"]
FINAL_ARMS = ["00", "01", "10", "11", "open", "ppo"]

N = 8
H = 64
BATCHES = 12          # 12 * 512 = 6,144 joint steps/round -> 18,432 exact joint steps per 3-round path
DEV = 64              # 4 games per cell x 16 cells (multiple of 16 and N=8)
TEST = 96             # 6 games per cell x 16 cells -> 1,152 paired blind ID games across 12 seeds
OOD = 48              # 3 games per cell x 16 cells -> 576 paired blind 3s2z OOD games across 12 seeds
CTX_DIM = 24          # 1 + 7 own_obs + 8 local_geo + 8 detached gru_out

# Strictly disjoint panel seed blocks (all multiples of 16; disjoint from P7-P12 & next_smac 38M/40M)
DEVFIRST = 41100000
IDFIRST = 43100000
SHIFT = 43200000

STALKER, ZEALOT = "stalker", "zealot"


def ck(s):
    idx = [8100, 8200, 8300][SEEDS.index(s) % 3]
    return S.parent / f"runs/bicoskill_v15/seed_{idx}/k0/bc_20k/gen_bc_init.pt"


def read(p):
    return json.loads(Path(p).read_text())


def save(p, o):
    p = Path(p)
    p.parent.mkdir(exist_ok=True, parents=True)
    q = p.with_suffix(".new")
    q.write_text(json.dumps(o, indent=1, allow_nan=False, ensure_ascii=False))
    q.replace(p)


def sha(p):
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()


def trainseed(s, r):
    return 42000000 + SEEDS.index(s) * 100000 + r * 20000


def key(a, r):
    if not r:
        return "base"
    if a == "ppo":
        return "ppo" + str(r)
    if r == 1:
        return "init1"
    return a + str(r)


def node(a, r):
    if r == 1:
        return "init1"
    if r == 2:
        if a == "open":
            return "open2"
        if a in ("FO", "OF"):
            # Cross-exchange arms read BOTH joint2 and open2; handled explicitly in features.decision
            return "joint2"
        return "joint2"
    return a + str(r)


def required_plans(a, r):
    """Return list of plan node names that must exist before training (a, r)."""
    if a == "ppo":
        return []
    if r == 1:
        return ["init1"]
    if r == 2:
        if a == "00":
            return []
        if a == "open":
            return ["open2"]
        if a in ("FO", "OF"):
            return ["joint2", "open2"]
        return ["joint2"]
    # r == 3
    if a in ("00", "01"):
        return []
    return [a + "3"]


def calls():
    # Exact 6 unique GPT-6.3-Astra (high) calls per seed -> 12 * 6 = 72 calls total
    # FO2 and OF2 reuse joint2 & open2 with ZERO extra LLM calls!
    return [("11", 1), ("11", 2), ("open", 2), ("10", 3), ("11", 3), ("open", 3)]


def bits(a, r):
    if r == 1:
        return False, True
    if r == 3:
        return (a in ("10", "11", "open")), False
    if a in ("open", "FO", "OF"):
        return True, True
    return a[0] == "1", a[1] == "1"


def tasks():
    known = set()
    for r in (1, 2, 3):
        for a in ARMS:
            if r == 3 and a in ("FO", "OF"):
                continue  # FO and OF are pure Round-2 cross-exchange arms (zero R3 confound)
            k = key(a, r)
            if k not in known:
                yield a, r, k
            known.add(k)


def path(s):
    return Z / str(s)


def lead_mask(o):
    """Identify the single initially forward-deployed vanguard strictly from own local x > 12.0."""
    return (o[:, :, 87] * 32.0) > 12.0


def panel(seed):
    """1+2+2 staged-contact mirror encounter (ID: 2s3z mirror from next_smac/panel.py; OOD: 3s2z mirror).

    Block randomization: every 16 consecutive seeds from a multiple-of-16 boundary cover all 16 cells
    formed by (vanguard_type, early_stalker, contact_stalker, reserve_same_side).
    """
    ood = SHIFT <= seed < SHIFT + OOD
    block, offset = divmod(seed, 16)
    cell = int(np.random.default_rng(block).permutation(16)[offset])
    lead = STALKER if not (cell & 1) else ZEALOT
    early_s = bool(cell & 2)
    front_s = bool(cell & 4)
    aligned = bool(cell & 8)

    rng = np.random.default_rng(seed)
    sign = int(rng.choice([-1, 1]))
    cy = float(rng.uniform(13.25, 18.75))

    def loc(x, y):
        return [float(x + rng.uniform(-0.18, 0.18)), float(cy + sign * y + rng.uniform(-0.18, 0.18))]

    allies = [loc(14.55, 0.0), loc(7.0, 2.20), loc(6.55, 4.45), loc(3.25, -6.3), loc(3.65, -8.7)]
    edge = 6.4 if aligned else -6.4
    enemies = [
        loc(18.65, -1.20),
        loc(18.65, 1.20),
        loc(25.00, edge),
        loc(27.90, edge + 2.4),
        loc(27.85, edge - 2.4),
    ]

    if ood:
        n_s, n_z = 3, 2
        roster = [STALKER, STALKER, STALKER, ZEALOT, ZEALOT]
    else:
        n_s, n_z = 2, 3
        roster = [STALKER, STALKER, ZEALOT, ZEALOT, ZEALOT]

    def spare(used):
        return [STALKER] * (n_s - used.count(STALKER)) + [ZEALOT] * (n_z - used.count(ZEALOT))

    if ood:
        pair = [STALKER, STALKER] if early_s else [STALKER, ZEALOT]
        contact = [STALKER, STALKER] if front_s else [STALKER, ZEALOT]
    else:
        pair = [STALKER, ZEALOT] if early_s else [ZEALOT, ZEALOT]
        contact = [STALKER, ZEALOT] if front_s else [ZEALOT, ZEALOT]
    allies_order = [lead] + rng.permutation(pair).tolist()
    allies_order += rng.permutation(spare(allies_order)).tolist()

    enemy_order = rng.permutation(contact).tolist() + rng.permutation(spare(contact)).tolist()

    assert sorted(roster) == sorted(allies_order) == sorted(enemy_order), (allies_order, enemy_order, ood)

    return dict(
        seed=seed,
        ally_team=allies_order,
        enemy_team=enemy_order,
        ally_start_positions=allies,
        enemy_start_positions=enemies,
        meta=dict(
            seed=seed,
            cell=cell,
            vanguard=lead,
            early_stalker=early_s,
            contact_stalker=front_s,
            reserve_same_side=aligned,
            shift=ood,
        ),
    )


def check_panel_geometry(c):
    a, e = np.array(c["ally_start_positions"]), np.array(c["enemy_start_positions"])
    p = np.vstack((a, e))
    assert (p.min() > 2.0) and (p.max() < 30.0)
    assert (a[:, 0] > 12.0).sum() == 1 and a[0, 0] > 12.0
    assert np.min(np.linalg.norm(p[:, None] - p, axis=2) + np.eye(10) * 50.0) > 1.6
    gap = np.linalg.norm(a[1:] - a[0], axis=1)
    assert 7.2 < gap.min() < 9.5 and min(gap[2:]) > 11.0
    assert np.max(np.linalg.norm(e[:2] - a[0], axis=1)) < 5.3
    assert np.min(np.linalg.norm(e[2:] - a[0], axis=1)) > 9.0
    assert (np.sign(e[2, 1] - a[0, 1]) == np.sign(a[1, 1] - a[0, 1])) == c["meta"]["reserve_same_side"]


def reset(vec, start):
    for i, c in enumerate(vec.parents):
        c.send(("eval_reset", (panel(start + i), True)))
    rows = [c.recv() for c in vec.parents]
    for k, (o, state, av, m) in enumerate(rows, start):
        assert m["seed"] == k and o.shape == (5, 92) and state.shape == (130,) and av.shape == (5, 11)
        expected = [3, 2, 0] if m["shift"] else [2, 3, 0]
        assert np.array_equal(o[:, -3:].sum(0), expected), (o[:, -3:].sum(0), expected)
        lm = lead_mask(o[None])[0]
        assert int(lm.sum()) == 1, f"Expected 1 forward vanguard, got {int(lm.sum())}"
    return [np.stack(v) for v in list(zip(*rows))[:3]] + [list(t[-1] for t in rows)]
