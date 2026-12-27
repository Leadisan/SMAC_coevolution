"""Round-two P9 deployment-by-demand exchange. No new plans or development rollout."""
from __future__ import annotations

import argparse
import fcntl
import json
import shutil
import time
from pathlib import Path
from types import FunctionType, SimpleNamespace

import numpy as np
import torch

# Imported via run.sh, with p9/smac before p9/craft.
import core
import contract
import features
import play
import train as p9
from paper_coev.protocol import digest

ROOT = Path(__file__).resolve().parents[2]
SOURCE = ROOT / "runs/bicoskill_p9/smac"
DEST = ROOT / "runs/p9_exchange/smac"
MANIFEST = ROOT / "reviews/20261227_bicoskill/exchange_plans.jsonl"
MANIFEST_HASH = "644c5e9091baeee635482e6afe842d3ab4bc5df5b734102a4469de8f880cf3d6"
SEAL_HASH = "822d2d9c61025b346646a04e1dcd214d49908e4cb2f92683621c61d88c8fe036"
RUNNER_HASH = core.sha(__file__)
FIRST, COUNT = 29110000, 80
STEPS = 6144
KEYS = {"FF": "112", "FO": "FO", "OF": "OF", "OO": "open2"}
NEW = ("FO", "OF")
PLANS = {"F": "joint2", "O": "open2"}
PANEL = [core.panel(k) for k in range(FIRST, FIRST + COUNT)]
PANEL_HASH = digest(PANEL)


def plan_rows():
    assert core.Z == SOURCE and Path(p9.__file__).resolve() == ROOT / "p9/smac/train.py"
    assert core.BATCHES * core.N * core.H == STEPS and COUNT % core.N == 0
    assert all(not p["meta"]["shift"] for p in PANEL)
    assert core.sha(MANIFEST) == MANIFEST_HASH and core.sha(SOURCE / "sealed.json") == SEAL_HASH
    data = [json.loads(line) for line in MANIFEST.read_text().splitlines()]
    rows = {(r["seed"], r["arm"]): r for r in data if r["domain"] == "smac"}
    assert set(rows) == {(s, a) for s in core.SEEDS for a in KEYS} and len(data) == 120
    return rows


def sealed_source(s, k, seal):
    d = core.path(s)
    f = d / f"{k}.json"
    assert core.sha(f) == seal["stages"][f"{s}/{k}"]
    r = core.read(f)
    w = core.ck(s) if k == "base" else d / f"{k}.pt"
    assert core.sha(w) == r["ck"]
    return r


def check_training(s, r, cfg, reference):
    assert r["parent"] == cfg["parent"] == "init1"
    assert r["parent_model"] == cfg["parent_sha"]
    assert r["bank"] == cfg["bank"] and r["tactics"] == cfg["tactics"]
    assert r["rng"] == cfg["schedule"]["rng"] == s * 100 + 2
    assert len(r["ledger"]) == core.BATCHES
    assert all(b["steps"] == core.N * core.H and len(b["updates"]) == 4 for b in r["ledger"])
    assert sum(b["steps"] for b in r["ledger"]) == cfg["joint_steps"] == STEPS
    first = core.trainseed(s, 2)
    assert first == cfg["schedule"]["first_layout"] and r["training_resets"]
    assert all(v["seed"] == first + i for i, v in enumerate(r["training_resets"]))
    # Variable episode lengths change how many layouts fit the exact step budget.
    for x, y in zip(reference, r["training_resets"]):
        assert (x["seed"], x["initial_state_hash"]) == (y["seed"], y["initial_state_hash"])


def preflight(s, rows, seal, cpu=False):
    d = core.path(s)
    sealed_source(s, "base", seal)
    init = sealed_source(s, "init1", seal)
    programs = {l: d / "plans" / f"{k}.json" for l, k in PLANS.items()}
    refs = {a: sealed_source(s, KEYS[a], seal) for a in ("FF", "OO")}
    assert (d / "states.npz").is_file()
    for a, k in KEYS.items():
        cfg = rows[s, a]
        t, h = [programs[c] for c in a]
        assert cfg["parent_sha"] == init["ck"]
        assert cfg["T_plan_sha"] == core.sha(t) and cfg["D_plan_sha"] == core.sha(h)
        assert cfg["bank"] == init["bank"] + core.read(h)["invent"]
        assert cfg["tactics"] == {key: core.read(t)[key] for key in contract.blank()}
        assert cfg["existing_node"] == (None if a in NEW else k)
        features.validate(cfg["bank"], cfg["tactics"])
        if a not in NEW:
            check_training(s, refs[a], cfg, refs["FF"]["training_resets"])
        if cpu:
            with np.load(d / "states.npz") as z:
                b, reward, _, geo = features.signals(
                    cfg["bank"], z["o"], z["av"], z["prev"], z["t"], z["lead"], cfg["tactics"])
                assert all(np.isfinite(x).all() for x in (b, reward, geo))
            net, w = play.new(s, "init1" if a in NEW else k, cfg["bank"], dev="cpu")
            assert tuple(w.shape) == (core.CTX_DIM, features.dim(cfg["bank"]))
            if a in NEW:
                assert not w[:, features.dim(init["bank"]):].count_nonzero().item()
            del net, w
    return refs


def local(s):
    return DEST / str(s)


def bind(fn, **overrides):
    """Run the original function bytecode with per-invocation IO and policy bindings."""
    return FunctionType(fn.__code__, dict(fn.__globals__, **overrides),
                        fn.__name__, fn.__defaults__, fn.__closure__)


def crossed(s, a, cfg, ref):
    d = local(s)
    r = core.read(d / f"{a}.json")
    assert r["seed"] == s and r["name"] == a and r["plan_hash"] == digest(cfg)
    assert core.sha(d / f"{a}.pt") == r["ck"] and r["actor_change"] > 0
    assert not r["dev"] and not r["probe_dev"] and not r["diagnostic_steps"]
    check_training(s, r, cfg, ref)
    return r


def train_cross(vec, s, a, cfg, ref):
    assert a in NEW and not (local(s) / "frozen.json").exists()
    d, original = local(s), core.path(s)
    src = original / "states.npz"
    shutil.copyfile(src, d / "states.npz")
    assert core.sha(src) == core.sha(d / "states.npz")

    def proposal(directory, arm, r, row):
        assert (directory, arm, r) == (d, a, 2) and row["ck"] == cfg["parent_sha"]
        return cfg["bank"], cfg["tactics"]

    def read_parent(path):
        assert path == d / "init1.json"
        return core.read(original / "init1.json")

    def commit(path, row):
        assert path == d / f"{a}.json" and not path.exists()
        check_training(s, row, cfg, ref)
        row.update(seed=s, name=a, plan_hash=digest(cfg), runner_sha=RUNNER_HASH,
                   T_plan_sha=cfg["T_plan_sha"], D_plan_sha=cfg["D_plan_sha"],
                   diagnostic_steps=0, probe={})
        core.save(path, row)

    # Keep round=2, including trainseed(), RNG, actor/critic, PPO updates, rewards,
    # contextual weights, initialization and initial-state hashing exactly as in P9.
    # Only post-checkpoint measurements are skipped, as no third-round planner runs.
    policy = SimpleNamespace(policy=proposal, target=lambda *_: None, switch=lambda *_: {})
    fn = bind(p9.train, Z=DEST, path=local, read=read_parent, save=commit, ct=policy,
              key=lambda arm, r: a if r == 2 else core.key(arm, r),
              measure=lambda *args: ([], {}, []) if args[5] else [])
    fn(vec, s, a, 2)
    crossed(s, a, cfg, ref)


def freeze(s, rows, refs):
    records = dict(refs)
    for a in NEW:
        records[a] = crossed(s, a, rows[s, a], refs["FF"]["training_resets"])
    record = dict(seed=s, panel=PANEL_HASH, first=FIRST, count=COUNT,
                  source=SEAL_HASH, manifest=MANIFEST_HASH,
                  branches={a: dict(k=k, ck=records[a]["ck"], plan_hash=digest(rows[s, a]),
                                    cfg=digest([records[a]["bank"], records[a]["tactics"], k]))
                            for a, k in KEYS.items()})
    path = local(s) / "frozen.json"
    if not path.exists():
        core.save(path, record)
    assert core.read(path) == record
    return record, core.sha(path)


def check_held(data, meta, expected):
    assert all(data[k] == v for k, v in meta.items())
    eps = data["episodes"]
    assert len(eps) == COUNT
    hashes = []
    for x, panel in zip(eps, PANEL):
        assert all(x[k] == v for k, v in panel["meta"].items())
        assert x["win"] in (0, 1) and x["trace"]
        assert all(len(t) == 20 for t in x["trace"])
        hashes.append(x["initial_state_hash"])
    assert len(set(hashes)) == COUNT and (expected is None or expected == hashes)
    assert data["steps"] == sum(len(x["trace"]) for x in eps)
    assert digest(eps) == data["episode_hash"]
    return hashes


def evaluate_all(pool, s, rows, refs):
    frozen, stamp = freeze(s, rows, refs)
    hashes = None
    for a, k in KEYS.items():
        dest = DEST / "held" / str(s) / f"{a}.json"
        meta = dict(seed=s, name=a, tag="id", stamp=stamp, **frozen["branches"][a])
        if dest.exists():
            hashes = check_held(core.read(dest), meta, hashes)
            continue
        cfg = rows[s, a]
        load = bind(play.new, path=local) if a in NEW else play.new
        model = load(s, k, cfg["bank"])
        print("test", s, a, k, time.time(), flush=True)
        eps = play.evaluate(pool(), s, k, cfg["bank"], cfg["tactics"], FIRST, COUNT,
                            collect_profiles=False, model_override=model)
        data = dict(**meta, episodes=eps, steps=sum(len(x["trace"]) for x in eps),
                    episode_hash=digest(eps), runner_sha=RUNNER_HASH)
        hashes = check_held(data, meta, hashes)
        core.save(dest, data)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("phase", choices=["check", "train", "eval"])
    parser.add_argument("lane", type=int)
    parser.add_argument("lanes", type=int)
    args = parser.parse_args()
    assert 0 <= args.lane < args.lanes
    seeds = core.SEEDS[args.lane::args.lanes]
    rows = plan_rows()
    seal = core.read(SOURCE / "sealed.json")
    if args.phase == "check":
        for s in seeds:
            preflight(s, rows, seal, cpu=True)
        print("Offline OK", seeds, "panel", PANEL_HASH)
        return
    assert play.device.type == "cuda"
    vec = None

    def pool():
        nonlocal vec
        if vec is None:
            vec = play.StrictVec(core.N, base_seed=seeds[0] * 100)
        return vec

    try:
        for s in seeds:
            refs = preflight(s, rows, seal)
            d = local(s)
            d.mkdir(parents=True, exist_ok=True)
            with (d / ".lock").open("a") as lock:
                fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
                if args.phase == "train":
                    ref = refs["FF"]["training_resets"]
                    for a in NEW:
                        if (d / f"{a}.json").is_file():
                            crossed(s, a, rows[s, a], ref)
                            continue
                        print("train", s, a, time.time(), flush=True)
                        train_cross(pool(), s, a, rows[s, a], ref)
                    freeze(s, rows, refs)
                else:
                    evaluate_all(pool, s, rows, refs)
    finally:
        if vec is not None:
            vec.close()
    print("complete", args.phase, args.lane, time.time(), flush=True)


if __name__ == "__main__":
    main()
