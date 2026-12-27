"""Controls for follow-up experiments in the SMACv2 simulator."""
import json
from pathlib import Path
import numpy as np
import torch
from paper_coev.config import ROOT
from paper_coev.coev_v5.protocol_v5 import candidates, Exclusions, sha
from paper_coev.coev_v41.networks_v41 import load_v41_model
from paper_coev.coev_v52.run_v52_coev_main import V52CoordinatorRunner
from paper_coev.protocol import assert_paired, digest, save_json, validate_panel
from .stats import compare

RUNS = ROOT / "paper_coev/runs"
V52 = RUNS / "bicoskill_v52_main_s1400"
SHARED = V52 / "shared"
CPU = torch.device("cpu")


def require(ok, msg):
    if not ok:
        raise ValueError(msg)


def read(p):
    return json.loads(Path(p).read_text())


def fresh_panel(exclusions, name, seed, n):
    cases = []
    for c in candidates(name, seed, 50 * n):
        if exclusions.contains(c):
            continue
        exclusions.add(c)
        cases.append(dict(c, ep_idx=len(cases)))
        if len(cases) == n:
            break
    require(len(cases) == n, "cannot fill panel")
    return validate_panel(dict(schema="paired-smacv2-panels-v1", study="bicoskill_v5", suite=name,
                               race="protoss", regime="in_dist", n_units=5, seed=seed, n_episodes=n,
                               cases=cases, sha256=digest(cases)))


def plan(version):
    return dict(rationale="frozen rule", regroup_version=version, regroup_on_spread=version != "none",
                regroup_on_compact=False, regroup_max_dist=14, early_contact_handover=True)


def load(path, device=CPU):
    return load_v41_model(path, device)[0].eval()


def evaluate(vec, p, cb, library, version, device=CPU, column="dev_eval"):
    require(version == "none" or version in library, "missing option")
    runner = V52CoordinatorRunner(plan(version), library, cb, vec.n_envs, device)
    data = vec.evaluate_panel(p, runner, column=column)
    assert_paired(data, data)
    require(data["panel_sha256"] == p["sha256"] and len(data["episodes"]) == len(p["cases"]), "wrong panel")
    for c, e in zip(p["cases"],data["episodes"]):
        require((e["case_id"],e["seed"]) == (c["case_id"],c["seed"]), "case mismatch")
        t = e["planner_telemetry"]
        require(t["regroup_version"] == version, "failed plan dispatch")
        if version == "none":
            require(not t["regroup_triggered"], "unexpected trigger")
    require(data["outcomes"] == [int(e["won"]) for e in data["episodes"]], "outcome mismatch")
    return data


def paired(x, y):
    assert_paired(x, y)
    return compare(x["outcomes"], y["outcomes"])
