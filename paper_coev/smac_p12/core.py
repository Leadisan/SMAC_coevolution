"""Core constants, Two-Wave Sequential Attrition panel generator, and DAG specification for SMACv2 P12."""
from pathlib import Path
import hashlib
import json
import numpy as np
import os
import sys
import time

S = Path(__file__).resolve().parent
Z = S.parent / "runs/smac_p12"
# 6 balanced seeds across 3 independent base checkpoints (2 x [8100, 8200, 8300]) -> 36 Gemini 4N High calls
SEEDS = list(range(32101, 32107))
ARMS = ["00", "01", "10", "11", "open", "ppo", "ippo"]
N = 8
H = 64
BATCHES = 16          # 16 * 512 = 8,192 joint steps/round -> 24,576 exact joint steps per 3-round path
DEV = 32              # 8 games per stratum
TEST = 120            # 30 games per stratum -> 720 paired blind ID games across 6 seeds
OOD = 60              # 15 games per stratum -> 360 paired blind OOD games across 6 seeds
CTX_DIM = 24          # 1 + 7 own_obs + 8 local_geo + 8 detached gru_out
WAVE2_DEADLINE = 30

# Strictly disjoint panel seed ranges (>= 25M, disjoint from P7-P11 < 24M and Stage-0 CALIB 24M)
DEVFIRST = 25100000
IDFIRST = 27100000
SHIFT = 27200000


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
    return 26000000 + SEEDS.index(s) * 100000 + r * 20000


def key(a, r):
    if not r:
        return "base"
    if a in ("ppo", "ippo"):
        return a + str(r)
    if r == 1:
        return "init1"
    if r == 2 and a == "11":
        return "112"
    return a + str(r)


def node(a, r):
    if r == 1:
        return "init1"
    if r == 2 and a != "open":
        return "joint2"
    return a + str(r)


def needs_plan(a, r):
    if a in ("ppo", "ippo"):
        return False
    if a == "00":
        return r == 1
    if a == "01":
        return r in (1, 2)
    return True


def calls():
    # Exact 6 unique calls per seed -> 9 * 6 = 54 calls total (fits cleanly inside 1 agy quota window!)
    # Active planning arms (11, 10, open) each make exact 3 decisions (R1: D1, R2: T2+D2, R3: T3).
    return [("11", 1), ("11", 2), ("open", 2), ("10", 3), ("11", 3), ("open", 3)]


def bits(a, r):
    if r == 1:
        return False, True
    if r == 3:
        # Round 3 is pure T3 consolidation + PPO co-adaptation (no raw uncalibrated D3)
        return (a in ("10", "11", "open")), False
    if a == "open":
        return True, True
    return a[0] == "1", a[1] == "1"


def tasks():
    known = set()
    for r in (1, 2, 3):
        for a in ARMS:
            k = key(a, r)
            if k not in known:
                yield a, r, k
            known.add(k)


def path(s):
    return Z / str(s)


def lead_mask(o):
    """Identify initially forward-deployed units strictly from own normalized x > 0.42 (`x_map > 13.44`)."""
    return (o[:, :, 87] * 32.0) > 13.44


def panel(k):
    """Two-Wave Sequential Attrition Protoss Encounter (`g13_2c` calibrated on Stage-0 24M)."""
    rng = np.random.default_rng(k)
    far = (k % 4) >= 2
    stalker_lead = (k % 2) == 0
    ood = SHIFT <= k < SHIFT + OOD
    cy = float(rng.uniform(13.0, 19.0))
    side = float(rng.choice([-1.0, 1.0]))

    vanguard = "stalker" if stalker_lead else "zealot"
    if ood:
        # OOD composition shift (3 Stalker + 1 Zealot + 1 Colossus) + ranged Wave 1 + unseen same-side Wave-2 flank
        partner = "stalker" if not stalker_lead else "zealot"
        rear_pool = ["stalker", "stalker", "colossus"]
        enemy_team = ["zealot", "stalker", "stalker", "colossus", "colossus"]
        w2_side = side
    else:
        # ID 2s2z1c: 2 fragile forward units (vanguard + zealot) caught 2v3 far east; Rear [3 allies incl. Colossus] far west
        partner = "zealot"
        rear_pool = ["stalker", "zealot", "colossus"] if stalker_lead else ["stalker", "stalker", "colossus"]
        enemy_team = ["zealot", "zealot", "stalker", "colossus", "colossus"]
        w2_side = -side

    ally_team = [vanguard, partner] + rng.permutation(rear_pool).tolist()

    fwd_cx = 21.4
    fwd_pos = np.array([
        [fwd_cx + rng.uniform(-0.2, 0.2), cy - 0.65 + rng.uniform(-0.15, 0.15)],
        [fwd_cx - 0.2 + rng.uniform(-0.2, 0.2), cy + 0.65 + rng.uniform(-0.15, 0.15)],
    ])
    rear_cx = 2.4 if far else 3.6
    rear_dy = rng.uniform(9.8, 11.2) if far else rng.uniform(6.8, 8.2)
    rear_center = np.array([rear_cx, np.clip(cy + side * rear_dy, 3.8, 28.2)])
    for _ in range(1000):
        rear_pos = rear_center + rng.uniform([-0.8, -1.5], [0.8, 1.5], (3, 2))
        rear_pos[:, 0] = np.clip(rear_pos[:, 0], 2.2, 5.8)
        rear_pos[:, 1] = np.clip(rear_pos[:, 1], 3.0, 29.0)
        if (np.linalg.norm(rear_pos[:, None] - rear_pos[None, :], axis=2) + 5 * np.eye(3)).min() > 1.4:
            break

    w2_y = float(np.clip(cy + w2_side * rng.uniform(3.2, 4.6), 3.8, 28.2))
    w2_x = 15.5
    enemy_pos = np.array([
        [22.7 + rng.uniform(-0.15, 0.15), cy - 0.85 + rng.uniform(-0.15, 0.15)],
        [22.7 + rng.uniform(-0.15, 0.15), cy + 0.85 + rng.uniform(-0.15, 0.15)],
        [23.3 + rng.uniform(-0.2, 0.2), cy + rng.uniform(-0.2, 0.2)],
        [w2_x + rng.uniform(-0.3, 0.3), w2_y],
        [w2_x + 0.8 + rng.uniform(-0.3, 0.3), np.clip(w2_y - w2_side * 1.3, 3.5, 28.5)],
    ])

    return dict(
        seed=k,
        ally_team=ally_team,
        enemy_team=enemy_team,
        ally_start_positions=np.vstack([fwd_pos, rear_pos]).tolist(),
        enemy_start_positions=enemy_pos.tolist(),
        wave2=dict(wave1_count=3, deadline=WAVE2_DEADLINE),
        meta=dict(seed=k, far=far, vanguard=("stalker" if stalker_lead else "zealot"), shift=ood),
    )


def reset(vec, start):
    for i, c in enumerate(vec.parents):
        c.send(("eval_reset", (panel(start + i), True)))
    rows = [c.recv() for c in vec.parents]
    for k, (o, state, av, m) in enumerate(rows, start):
        assert m["seed"] == k and o.shape == (5, 92) and state.shape == (130,) and av.shape == (5, 11)
        expected = [3, 1, 1] if m["shift"] else [2, 2, 1]
        assert np.array_equal(o[:, -3:].sum(0), expected), (o[:, -3:].sum(0), expected)
        lm = lead_mask(o[None])[0]
        assert int(lm.sum()) == 2, f"Expected 2 forward allies, got {int(lm.sum())}"
    return [np.stack(v) for v in list(zip(*rows))[:3]] + [list(t[-1] for t in rows)]
