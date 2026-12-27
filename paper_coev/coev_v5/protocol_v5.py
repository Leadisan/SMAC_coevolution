"""Freeze inputs and validate complete, strictly paired evaluation receipts."""

from __future__ import annotations

import hashlib
import json
from collections import Counter
from pathlib import Path

from paper_coev.config import ROOT
from paper_coev.protocol import (
    assert_paired,
    case_to_spec,
    digest,
    paired_stats,
    validate_panel,
)
from paper_coev.vec_env import (
    SMACv2EpisodeFactory,
    classify_opening_regime,
    extract_public_step_info,
)

from .coordinator_v5 import GENERAL, SPECIALIST
from .ledger_env import COLUMNS

BASE = ROOT / "paper_coev"
RUNS = BASE / "runs"
WEIGHT_DIR = RUNS / "bicoskill_v41_s101" / "skills"
CHECKPOINTS = {
    "regroup": ("model_final.pt", "8349862443aaf876eb3f7fd5be543e083037b179826b4ab2aaeb1457ca01b7a3"),
    GENERAL: ("model_best_train.pt", "49f56dc4b2ee8936280ca28bd78a1519bb5490158927e6a5347163a2ee6ea9ca"),
    SPECIALIST: ("model_final.pt", "e9e8c8ce348419822cf368dc1e72e2f6eb9259da5de4ab95d9df3c3b5548733d"),
}
FROZEN = {
    BASE / "vec_env.py": "fe5396753018f79b140c122f56cdb3a2994a34ea747132477de47c5d65a77088",
    BASE / "DELIVERY_C1.json": "5591eba71fa3837f974b13ee6e1b20f5489279216ff75b7e2d426f16e5b5b728",
    ROOT
    / "baselines/BASELINE_LOCK.json": "9a0caf58c5cb4cb5437664318b0323810175a1a461d86817c82d562ff5d6f241",
}
PANEL_SIZES = {"p0_24": 24, "dev_measure_120": 120, "dev_select_200": 200}


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def inputs():
    for path, expected in FROZEN.items():
        if sha(path) != expected:
            raise RuntimeError(f"frozen input changed: {path}")
    weights = {}
    for sid, (name, checksum) in CHECKPOINTS.items():
        path = WEIGHT_DIR / sid / name
        if sha(path) != checksum:
            raise RuntimeError(f"wrong V4.1 checkpoint: {sid}")
        weights[sid] = dict(path=str(path), sha256=checksum)
    paths = [*FROZEN, *Path(__file__).resolve().parent.glob("*.py")]
    paths.extend(
        BASE / p
        for p in (
            "sc2_worker_proc.py",
            "config.py",
            "protocol.py",
            "networks.py",
            "coev_options/options.py",
            "diagnostics/skill_worker_20261210.py",
            "coev_v41/upper_v41.py",
            "coev_v41/skills_v41.py",
            "coev_v4/networks_v4.py",
            "coev_v41/networks_v41.py",
        )
    )
    paths.append(ROOT / "baselines/repos/smacv2/smacv2/env/starcraft2/starcraft2.py")
    return dict(K=weights, source={str(p.relative_to(ROOT)): sha(p) for p in paths})


def _identity(spec):
    # Independent of file, seed, suite, study, and generator's bookkeeping fields.
    return digest(
        [spec[k] for k in ("ally_team", "enemy_team", "ally_start_positions", "enemy_start_positions")]
    )


class Exclusions:
    def __init__(self):
        self.ids, self.seeds, self.configs = set(), set(), set()
        self.files = {}

    def contains(self, case):
        key = _identity(case_to_spec(case))
        return key in self.configs or case.get("case_id") in self.ids or case.get("seed") in self.seeds

    def add(self, case, *, require_new=True):
        key = _identity(case_to_spec(case))
        cid, seed = case.get("case_id"), case.get("seed")
        if require_new and (key in self.configs or cid in self.ids or seed in self.seeds):
            raise ValueError("duplicate reset configuration, case or seed")
        self.ids.add(cid)
        self.seeds.add(seed)
        self.configs.add(key)

    @classmethod
    def historical(cls, active=None):
        data = cls()
        protocol = active / "protocol.json" if active else None
        if protocol and protocol.exists():
            # A new study elsewhere must not retroactively change this inventory.
            archived = json.loads(protocol.read_text())["history"]
            files = {ROOT / key for key in archived}
            if any(not p.resolve().is_relative_to(ROOT) or p.suffix != ".json" for p in files):
                raise ValueError("invalid historical manifest")
        else:
            files = set(RUNS.glob("*/panels/*.json")) | set(RUNS.glob("*/*panel*.json"))
            files.add(ROOT / "baselines/protocols/panels_v1.json")
        for path in sorted(files):
            if path.name == "manifest.json" or path.parent == active:
                continue
            doc = json.loads(path.read_text())
            if path.name == "frozen_panels.json":
                rows = [c for panel in doc["panels"].values() for c in validate_panel(panel)["cases"]]
            elif "cases" in doc:
                rows = validate_panel(doc)["cases"]
            else:
                rows = doc["episodes"]
                # The first-generation panels only carried a panel-level seed.
                data.seeds.add(doc.get("seed"))
            for row in rows:
                data.add(row, require_new=False)
            data.files[str(path.relative_to(ROOT))] = sha(path)
        return data


def candidates(name, seed, n):
    factory = SMACv2EpisodeFactory("protoss", "in_dist", 5, seed)
    for i in range(n):
        spec = factory.next_spec()
        reset = dict(team_gen=dict(ally_team=spec["ally_team"], enemy_team=spec["enemy_team"], id=0))
        for k in ("ally_start_positions", "enemy_start_positions"):
            reset[k] = dict(item=spec[k], id=0)
        identity = dict(
            race="protoss",
            study="bicoskill_v5",
            suite=name,
            seed=seed + i,
            geometry=spec["meta"]["spawn_kind"],
            reset_config=reset,
        )
        yield dict(**identity, case_id=digest(identity))


def _stratify(vec, source, quota, receipts):
    """Inspect ONLY step-zero allied observations. Geometry labels are not layout labels."""
    counts = Counter()
    selected = []
    for parent in vec.parents:
        parent.send(("eval_mode", None))
    for parent in vec.parents:
        parent.recv()
    while len(selected) < quota * 2:
        batch = []
        for parent in vec.parents:
            case = next(source, None)
            if case is None:
                break
            batch.append(case)
            parent.send(("eval_reset", (case_to_spec(case), True)))
        if not batch:
            raise RuntimeError("strata did not fill")
        for parent, case in zip(vec.parents[: len(batch)], batch, strict=True):
            obs, _, avail, meta = parent.recv()
            op = classify_opening_regime(extract_public_step_info(obs, avail, "protoss"))
            layout = op["spawn_layout"]
            keep = counts[layout] < quota
            receipts.append(
                dict(
                    case_id=case["case_id"],
                    initial_state_hash=meta["initial_state_hash"],
                    layout=layout,
                    accepted=keep,
                )
            )
            if keep:
                selected.append(case)
                counts[layout] += 1
    return selected


def freeze_panels(vec, seed, exclusions):
    panels, screening = {}, {}
    for j, (name, n) in enumerate(PANEL_SIZES.items()):
        base = seed + 10000 * j
        seen_local = set()

        def _unique_stream(b=base, m=n):
            for c in candidates(name, b, 30 * m):
                if exclusions.contains(c):
                    continue
                k = _identity(case_to_spec(c))
                if k in seen_local:
                    continue
                seen_local.add(k)
                yield c

        stream = _unique_stream()
        if name == "dev_select_200":
            cases = [next(stream) for _ in range(n)]
        else:
            screening[name] = []
            cases = _stratify(vec, stream, n // 2, screening[name])
        for i, case in enumerate(cases):
            exclusions.add(case)
            case["ep_idx"] = i
        panels[name] = validate_panel(
            dict(
                schema="paired-smacv2-panels-v1",
                study="bicoskill_v5",
                suite=name,
                race="protoss",
                regime="in_dist",
                n_units=5,
                seed=base,
                n_episodes=n,
                cases=cases,
                sha256=digest(cases),
            )
        )
    if sum(vec.counts().values()) != 0:
        raise RuntimeError("screening must not take any native action")
    return panels, screening


def audit_evaluation(panel, result, plan, weights, semantics, screening=None):
    cases = validate_panel(panel)["cases"]
    assert_paired(result, result)
    if len(result["episodes"]) != len(cases) or result["panel_sha256"] != panel["sha256"]:
        raise ValueError("incomplete or incorrect panel")
    known = {x["case_id"]: x for x in screening or [] if x["accepted"]}
    seen = set()
    for case, e in zip(cases, result["episodes"], strict=True):
        h = e["initial_state_hash"]
        if (
            case["case_id"] != e["case_id"]
            or case["seed"] != e["seed"]
            or h in seen
            or e["won"] not in (0, 1)
            or e["ep_len"] < 1
        ):
            raise ValueError("wrong case, duplicate start or invalid episode")
        seen.add(h)
        op = e["opening_regime"]
        if screening is not None:
            x = known[case["case_id"]]
            if x["initial_state_hash"] != h or x["layout"] != op["spawn_layout"]:
                raise ValueError("screened opening did not reproduce")
        t = e["planner_telemetry"]
        permit, sid = plan.route(op)
        if (
            t["plan_id"] != plan.key
            or t["opening_regime"] != op
            or any(t[key] != value for key, value in semantics.items())
            or t["permitted"] != permit
            or t["routed_combat_skill"] != sid
            or t["step_count"] != e["ep_len"]
            or sum(t["skill_beats"].values()) != e["ep_len"]
        ):
            raise ValueError("incomplete or inconsistent telemetry")
        if t["eligible"] != (7 <= t["gate_distance"] <= plan.max_distance):
            raise ValueError("distance gate failure")
        if t["already_ready"] != (t["init_max_dist"] <= 3.5):
            raise ValueError("inconsistent start readiness")
        called = permit and t["eligible"] and not t["already_ready"]
        local = t["option_result"]
        if (local is not None) != called:
            raise ValueError("silent option fallback")
        length = local["steps"] if called else 0
        if called and not (0 < length <= min(24, e["ep_len"])):
            raise ValueError("invalid option duration")
        expected = {"regroup": length} if called else {}
        if length < e["ep_len"]:
            expected[sid] = e["ep_len"] - length
        if expected != t["skill_beats"] or [s["skill"] for s in t["segments"]] != list(expected):
            raise ValueError("missing or unexpected skill dispatch")
        for segment in t["segments"]:
            model = segment["skill"]
            if (
                segment["checkpoint_sha256"] != weights[model]
                or segment["owners"] != [model] * 5
                or segment["start"] != (0 if model == "regroup" else length)
            ):
                raise ValueError("incorrect weight, timing or role")
        transitioned = 0 < length < e["ep_len"]
        if len(t["handovers"]) != int(transitioned) or (called and local["ended_battle"] == transitioned):
            raise ValueError("handover/terminal mismatch")
        if transitioned:
            handoff = t["handovers"][0]
            if handoff["step"] != length or handoff["successor"] != sid:
                raise ValueError("handover index or identity mismatch")
            if t["gru"] == "reset" and (handoff["hidden_norm"] != 0 or handoff["last_action_norm"] != 0):
                raise ValueError("successor received stale hidden state or action")
            if t["gru"] == "shadow" and not (
                handoff["hidden_norm"] > 0 and handoff["last_action_norm"] > 0
            ):
                raise ValueError("shadow state was not advanced")
    steps = dict.fromkeys(COLUMNS, 0)
    steps["dev_eval"] = sum(e["ep_len"] for e in result["episodes"])
    if (
        result["steps"] != steps
        or result["wins"] != sum(e["won"] for e in result["episodes"])
        or result["n"] != len(cases)
    ):
        raise ValueError("aggregate mismatch")
    return seen


def compare(first, second):
    if first["panel_sha256"] != second["panel_sha256"]:
        raise ValueError("cannot compare different panels")
    out = paired_stats(first, second)
    changed_schedule = changed_action = both = 0
    for x, y in zip(first["episodes"], second["episodes"], strict=True):
        if x["opening_regime"] != y["opening_regime"]:
            raise ValueError("mismatched observable opening")
        a, b = x["planner_telemetry"], y["planner_telemetry"]
        schedule = a["segments"] != b["segments"]
        action = a["actions_sha256"] != b["actions_sha256"]
        changed_schedule += schedule
        changed_action += action
        both += schedule and action
    return dict(
        out,
        changed_schedule=changed_schedule,
        changed_action=changed_action,
        jointly_changed=both,
        delta_pp=100 * out["net"] / out["n"],
    )


def information_gate(results, repeats):
    """First sample is primary. Holm family = prior plus both permutations."""
    controls = ("prior", "perm_1", "perm_2")
    contrasts = {}
    for i in range(repeats):
        target = results[f"measured_{i}"]
        block = {k: compare(results[f"{k}_{i}"], target) for k in (*controls, "local")}
        adjusted = 0.0
        for j, k in enumerate(sorted(controls, key=lambda k: block[k]["p_value"])):
            adjusted = min(1.0, max(adjusted, (len(controls) - j) * block[k]["p_value"]))
            block[k]["p_holm"] = adjusted
        contrasts[i] = block
    passed = all(
        contrasts[i][k]["net"] > 0 and contrasts[i][k]["jointly_changed"] > 0
        for i in range(repeats)
        for k in controls
    )
    passed &= all(contrasts[0][k]["p_holm"] < 0.05 for k in controls)
    baselines = {
        k: compare(results[k], results["measured_0"]) for k in ("global", "shrink", "probe_best6", "v41")
    }
    return dict(
        feedback_gate=bool(passed),
        same_information_lead=all(baselines[k]["net"] > 0 for k in ("global", "shrink")),
        contrasts=contrasts,
        non_language=baselines,
        interpretation="development only; no automatic training or test admission",
    )
