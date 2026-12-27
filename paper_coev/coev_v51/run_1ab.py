"""P3 frozen policies, one new 5v5 development panel. Default is an offline CPU preflight."""

from __future__ import annotations

import argparse
import fcntl
import json
import os
import re
from collections import Counter
from importlib.util import find_spec
from pathlib import Path

import numpy as np
import torch

from paper_coev.coev_v5.coordinator_v5 import (
    CONTEXTS,
    GENERAL,
    SPECIALIST,
    CoordinatorV5,
    Plan,
)
from paper_coev.coev_v5.ledger_env import LedgerEnv, read_journal
from paper_coev.coev_v5.protocol_v5 import (
    BASE,
    FROZEN,
    RUNS,
    Exclusions,
    audit_evaluation,
    candidates,
    sha,
)
from paper_coev.coev_v5.run_p0_p1 import read, stable
from paper_coev.coev_v41.networks_v41 import load_v41_model
from paper_coev.config import ROOT, SC2_PATH, SMAC_MAP_DIR, configure_runtime
from paper_coev.protocol import assert_paired, case_to_spec, digest, validate_panel

from .analysis import BOOTSTRAP, CONTRASTS, INTERACTIONS, analyze, markdown

SEED, N = 15_100_000, 120
POOL_SIZE = 16
PANEL_HASH = "7f256d4d6fbb076b8d07376333632277e03d71126822a6d02df8a39a3f61a99b"
P3 = RUNS / "bicoskill_v5_p3_s1230"
AUDIT = BASE / "reviews/20261213_v5_causal_audit/audit_completed.json"
AUDIT_HASH = "4f78042b0ff9cd44186c625d2012957c21d311e507b9a14034cdb40f670b5a38"
RUN = RUNS / "bicoskill_v51_1ab_s1510"
CPU = torch.device("cpu")
SEMANTICS = {"gru": "reset", "rally_mode": "clipped_west", "gate_mode": "clipped_west"}

# F11's R2 general slot was itself trained with weak_ranged_bal sampling.
WEIGHTS = {
    "R1": "shared/regroup_r1",
    "R2": "branches/F11/regroup_r2",
    "R3": "branches/F11/regroup_r3",
    "F11": "branches/F11/combat_r2",
    "SP": "branches/F11/combat_r3",
    "F00": "branches/F00/combat_r3",
    "F10": "branches/F10/combat_r3",
}
ARMS = {
    "A_off_G": (None, "F11", False),
    "A_off_S": (None, "F11", True),
    "A_R2_G": ("R2", "F11", False),
    "A_R2_S": ("R2", "F11", True),
    "A_R3_G": ("R3", "F11", False),
    "A_R3_S": ("R3", "F11", True),
    "B_F00_off": (None, "F00", False),
    "B_F00_on": ("R1", "F00", False),
    "B_F10_off": (None, "F10", False),
    "B_F10_on": ("R1", "F10", False),
}


def require(ok, label):
    if not ok:
        raise ValueError(label)


def pinned_weights():
    require(sha(AUDIT) == AUDIT_HASH, "P3 audit receipt changed")
    known = read(AUDIT)["p3_dev"]["checkpoint_hashes"]
    return {key: known[f"{sub}/model_final.pt"] for key, sub in WEIGHTS.items()}


def load_models():
    models = {}
    for key, checksum in pinned_weights().items():
        path = P3 / WEIGHTS[key] / "model_final.pt"
        require(sha(path) == checksum, f"checkpoint drift: {key}")
        model, meta = load_v41_model(path, CPU)
        expected = (97, 133, 5) if key.startswith("R") else (92, 130, 0)
        require((model.obs_dim, model.state_dim, model.goal_dim) == expected, key)
        require((model.race, model.n_agents, model.n_actions) == ("protoss", 5, 11), key)
        if key in ("R2", "R3", "SP"):
            parent = {"R2": "R1", "R3": "R2", "SP": "F11"}[key]
            require(Path(meta["init_ckpt"]) == P3 / WEIGHTS[parent] / "model_final.pt", key)
        models[key] = model.eval().requires_grad_(False)
    return models


def plan_for(name):
    rg, _, routed = ARMS[name]
    routes = tuple(
        (
            rg is not None and layout == "spread",
            SPECIALIST if routed and bucket != "melee_heavy__no_rare" else GENERAL,
        )
        for layout, bucket in CONTEXTS
    )
    return Plan(routes, max_distance=12.0)


def slots(name, values):
    # CoordinatorV5 requires all three slots. Inactive slots must never appear in a segment.
    rg, cb, _ = ARMS[name]
    return {
        "regroup": values[rg or ("R3" if cb == "F11" else "R1")],
        GENERAL: values[cb],
        SPECIALIST: values["SP"],
    }


def make_runner(name, models, n_envs):
    return CoordinatorV5(
        slots(name, models), slots(name, pinned_weights()), plan_for(name), n_envs, CPU, **SEMANTICS
    )


def make_panel(history):
    # No rejection sampling or seed shopping. A collision invalidates this preset.
    suite = "v51_1ab_dev120"
    cases = []
    for case in candidates(suite, SEED, N):
        history.add(case)
        cases.append(dict(case, ep_idx=len(cases)))
    require(len(cases) == N and digest(cases) == PANEL_HASH, "development panel drift")
    return validate_panel(
        {
            "schema": "paired-smacv2-panels-v1",
            "study": "bicoskill_v5",
            "suite": suite,
            "race": "protoss",
            "regime": "in_dist",
            "n_units": 5,
            "seed": SEED,
            "n_episodes": N,
            "cases": cases,
            "sha256": PANEL_HASH,
        }
    )


def nominal_counts(panel):
    """Design support only. Reset positions can move. Never used to route or score."""
    counts = Counter()
    for case in panel["cases"]:
        spec = case_to_spec(case)
        xy = np.asarray(spec["ally_start_positions"])
        team = spec["ally_team"]
        spread = np.linalg.norm(xy[:, None] - xy[None, :], axis=-1).max() > 5
        dist = np.linalg.norm(xy - np.clip(xy.mean(0), [3, 4], [8, 28]), axis=1).max()
        sp = team.count("zealot") <= 2 or "colossus" in team
        group = (
            "compact"
            if not spread
            else ("spread_below7" if dist < 7 else "spread_above12" if dist > 12 else "spread_7_12")
        )
        counts[group + ("_specialist" if sp else "_general")] += 1
    return dict(counts)


def inputs():
    for path, expected in FROZEN.items():
        require(sha(path) == expected, str(path))
    checksums = pinned_weights()
    for k, expected in checksums.items():
        require(sha(P3 / WEIGHTS[k] / "model_final.pt") == expected, k)
    binary = SC2_PATH / "Versions/Base75689/SC2_x64"
    require(os.access(binary, os.X_OK), "SC2 executable not found")
    for package in ("portpicker", "pysc2", "s2clientprotocol", "smacv2"):
        require(find_spec(package) is not None, f"missing worker dependency: {package}")
    files = [
        *FROZEN,
        binary,
        SMAC_MAP_DIR / "10gen_protoss.SC2Map",
        AUDIT,
        ROOT / "baselines/repos/smacv2/smacv2/env/starcraft2/starcraft2.py",
    ]
    files += [
        BASE / p
        for p in (
            "coev_v51/run_1ab.py",
            "coev_v51/analysis.py",
            "config.py",
            "protocol.py",
            "coev_v5/coordinator_v5.py",
            "coev_v5/ledger_env.py",
            "coev_v5/protocol_v5.py",
            "coev_v5/run_p0_p1.py",
            "coev_options/options.py",
            "coev_v41/skills_v41.py",
            "coev_v41/networks_v41.py",
            "coev_v41/upper_v41.py",
            "coev_v4/networks_v4.py",
            "networks.py",
            "sc2_worker_proc.py",
            "diagnostics/skill_worker_20261210.py",
        )
    ]
    return {
        "source": {str(p.relative_to(ROOT)): sha(p) for p in files},
        "weights": {
            k: {"path": str((P3 / v / "model_final.pt").relative_to(ROOT)), "sha256": checksums[k]}
            for k, v in WEIGHTS.items()
        },
    }


def protocol(active=None):
    history = Exclusions.historical(active)
    panel = make_panel(history)
    manifest = dict(
        protocol="BiCoSkill-V5.1-1AB-dev",
        seed=SEED,
        panel_sha256=PANEL_HASH,
        n=N,
        planned_games=N * len(ARMS),
        history=history.files,
        **inputs(),
        arms=ARMS,
        order=list(ARMS),
        plan_ids={k: plan_for(k).key for k in ARMS},
        semantics=SEMANTICS,
        early_contact_handover=True,
        gate="spread and 7 <= distance <= 12",
        specialist="routed and (melee_bucket != melee_heavy or rare_count >= 1)",
        n_envs=POOL_SIZE,
        device="cpu",
        torch=str(torch.__version__),
        numpy=np.__version__,
        strict_restart=True,
        bootstrap=BOOTSTRAP,
        contrasts=CONTRASTS,
        interactions=INTERACTIONS,
        nominal_only=nominal_counts(panel),
        training_steps=0,
        model_api_calls=0,
    )
    return manifest, panel


def check_arm(name, panel, result, previous):
    audit_evaluation(panel, result, plan_for(name), slots(name, pinned_weights()), SEMANTICS)
    eps = result["episodes"]
    require(result["outcomes"] == [int(e["won"]) for e in eps], "incorrect outcome vector")
    require(result["win_rate"] == round(result["wins"] / len(eps), 4), "incorrect win rate")
    for e in eps:
        t = e["planner_telemetry"]
        require(
            t["gate_distance"] == t["init_max_dist"] and np.isfinite(t["gate_distance"]),
            "inconsistent distance",
        )
        for key in ("actions_sha256", "prefix_sha256"):
            require(re.fullmatch("[0-9a-f]{64}", t[key]), key)
        op = e["opening_regime"]
        use_sp = ARMS[name][2] and (op["melee_bucket"] != "melee_heavy" or op["rare_count"] >= 1)
        require((t["routed_combat_skill"] == SPECIALIST) == use_sp, "P3 route mismatch")
    for other in previous.values():
        assert_paired(other, result)
        for x, y in zip(other["episodes"], eps, strict=True):
            a, b = x["planner_telemetry"], y["planner_telemetry"]
            for key in ("opening_regime", "gate_distance", "goal"):
                require(a[key] == b[key], f"opening mismatch: {key}")
            wa, wb = ([seg["checkpoint_sha256"] for seg in t["segments"]] for t in (a, b))
            if a["option_result"] and b["option_result"] and wa[0] == wb[0]:
                for key in ("prefix_sha256", "option_result"):
                    require(a[key] == b[key], f"shared regroup diverged: {key}")
            if wa == wb:
                require(
                    a["actions_sha256"] == b["actions_sha256"]
                    and x["won"] == y["won"]
                    and x["ep_len"] == y["ep_len"],
                    f"same executed weights diverged: {name} {x['case_id']}",
                )


def journals(folder, result):
    logs = [folder / f"worker_{i}.steps" for i in range(POOL_SIZE)]
    require(set(folder.glob("*.steps")) == set(logs), "wrong worker inventory")
    counts = Counter()
    for path in logs:
        counts.update(read_journal(path))
    require(counts == Counter(result["steps"]), "native steps disagree")
    return {p.name: sha(p) for p in logs}


def run_arm(name, models, panel, folder, previous):
    # Close and reconcile a pool before committing its arm. Never reuse a plan-only cache.
    runner = make_runner(name, models, POOL_SIZE)
    pool = LedgerEnv(POOL_SIZE, folder, SEED)
    try:
        result = pool.evaluate_panel(panel, runner, column="dev_eval")
    finally:
        pool.close()
    exits = [p.returncode for p in pool.procs]
    require(exits == [0] * POOL_SIZE, f"worker failure: {exits}")
    check_arm(name, panel, result, previous)
    return result, exits


def process(root, manifest, panel, mode, models=None):
    verify = mode == "verify"
    stable(root / "protocol.json", manifest, mode != "execute")
    stable(root / "dev_panel.json", panel, mode != "execute")
    results, receipts = {}, {}
    for name in ARMS:
        folder = root / "native" / name
        path = root / "evals" / f"{name}.json"
        receipt = root / "receipts" / f"{name}.json"
        saved = receipt.exists() or verify
        if saved:
            result = read(path)
            check_arm(name, panel, result, results)
            exits = [0] * POOL_SIZE
        else:
            require(not path.exists() and not folder.exists(), f"unsealed attempt: {name}")
            print(f"Evaluating {name} on {len(panel['cases'])} paired starts", flush=True)
            result, exits = run_arm(name, models, panel, folder, results)
            stable(path, result)
        stable(
            receipt,
            {
                "arm": name,
                "protocol": digest(manifest),
                "worker_exits": exits,
                "native": journals(folder, result),
                "result_sha256": sha(path),
            },
            saved,
        )
        results[name], receipts[name] = result, sha(receipt)
    require(inputs()["source"] == manifest["source"], "source drift during evaluation")
    report = analyze(results)
    report.update(receipts=receipts, panel_sha256=panel["sha256"], protocol_sha256=digest(manifest))
    stable(root / "summary.json", report, verify)
    doc = root / "REPORT.md"
    body = markdown(report)
    if doc.exists() or verify:
        require(doc.read_text() == body, "inconsistent report")
    else:
        with doc.open("x") as out:
            out.write(body)
    stable(
        root / "complete.json",
        {"summary_sha256": sha(root / "summary.json"), "report_sha256": sha(doc)},
        verify,
    )
    return report


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    modes = parser.add_mutually_exclusive_group()
    modes.add_argument("--execute", action="store_true", help="new live evaluation")
    modes.add_argument("--resume", action="store_true", help="live continuation between sealed arms")
    modes.add_argument("--verify", action="store_true", help="read-only replay of complete receipts")
    args = parser.parse_args(argv)
    os.environ["CUDA_VISIBLE_DEVICES"] = ""
    configure_runtime()
    torch.set_num_threads(1)
    require(not RUN.is_symlink(), "symlink run root")
    active = RUN if (RUN / "protocol.json").is_file() else None
    if not (args.execute or args.resume or args.verify):
        manifest, _ = protocol(active)
        models = load_models()
        for name in ARMS:
            make_runner(name, models, 1)
        print(
            json.dumps(
                dict(mode="offline_preflight", started_games=0, **manifest), indent=2, sort_keys=True
            )
        )
        return
    mode = "execute" if args.execute else "verify" if args.verify else "resume"
    if args.execute:
        require(not RUN.exists(), "run already exists")
    else:
        require(active is not None, "missing frozen protocol")
    manifest, panel = protocol(active)
    models = None if args.verify else load_models()
    if args.execute:
        RUN.mkdir(mode=0o700, exist_ok=False)
    # Lock the directory to keep replay read-only, including on an interrupted run.
    fd = os.open(RUN, os.O_RDONLY | os.O_DIRECTORY)
    try:
        fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
        report = process(RUN, manifest, panel, mode, models)
        print(
            json.dumps(
                {"mode": mode, "games": report["games"], "steps": report["steps"], "path": str(RUN)}
            )
        )
    finally:
        os.close(fd)


if __name__ == "__main__":
    main()
