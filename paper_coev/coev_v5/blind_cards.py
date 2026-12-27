"""Paired opening decisions. No names, episode IDs, files or holdout statistics in prompts."""

from __future__ import annotations

import json
from dataclasses import dataclass
from random import Random

from paper_coev.coev_v41.upper_v41 import (
    ALL_COMBAT_BUCKETS,
    plan_from_capability_card_v41,
)
from paper_coev.protocol import assert_paired, digest
from paper_coev.vec_env import wilson_ci

from .coordinator_v5 import (
    CONTEXTS,
    GENERAL,
    OPTIONS,
    SPECIALIST,
    SUCCESSORS,
    Plan,
    context,
)

ARMS = ("prior", "local", "measured", "perm_1", "perm_2")
PROBES = tuple((gate, sid) for gate in ("off", "spread", "all") for sid in SUCCESSORS)
PSEUDO_COUNT = 12


@dataclass(frozen=True)
class Codebook:
    cells: tuple[str, ...]
    choices: tuple[str, ...]

    @classmethod
    def make(cls, seed):
        rng = Random(seed)
        cells = [f"X{i:02d}" for i in range(len(CONTEXTS))]
        choices = [f"Y{i}" for i in range(len(OPTIONS))]
        rng.shuffle(cells)
        rng.shuffle(choices)
        return cls(tuple(cells), tuple(choices))

    def schema(self):
        props = {c: {"type": "string", "enum": sorted(self.choices)} for c in sorted(self.cells)}
        return dict(type="object", properties=props, required=list(props), additionalProperties=False)

    def decode(self, response):
        if set(response) != set(self.cells):
            raise ValueError("partial or unknown policy cells")
        return Plan(tuple(OPTIONS[self.choices.index(response[c])] for c in self.cells))


def prompt(codebook, card):
    # Identical instructions, label order and decision space across arms.
    data = dict(contexts=sorted(codebook.cells), choices=sorted(codebook.choices), observations=card)
    return (
        "Choose one team policy per observable opening context to maximize expected game wins. "
        "Contexts and policies are opaque IDs. Every policy is legal in every context. "
        "The same IDs have the same meaning throughout this request. "
        "Use only the supplied data. No tools, files, history, commands or web. "
        "A null metric is unknown. An optional first stage may not run. Its local completion "
        "is conditional on starting it. Durations are environment steps and losses are "
        "mean team vitality fractions. Where given, each cell compares complete policies "
        "on the same starts. Saved/lost count paired outcome flips versus the reference. "
        "Intervals are Wilson 95 percent intervals. Pool sparse evidence cautiously. "
        "Output only the requested JSON mapping, including cells with no measurements.\n"
        + json.dumps(data, sort_keys=True, allow_nan=False, separators=(",", ":"))
    )


def _signature(ep):
    t = ep["planner_telemetry"]
    return ep["won"], ep["ep_len"], t["actions_sha256"], t["option_result"], t["skill_beats"]


def paired_rows(probes):
    """Use the two redundant spread probes as consistency checks, never extra samples."""
    if set(probes) != set(PROBES):
        raise ValueError("incomplete 3x2 matrix")
    base = probes["off", GENERAL]
    for d in probes.values():
        assert_paired(base, d)
        if d["panel_sha256"] != base["panel_sha256"]:
            raise ValueError("mixed measurement panels")
    rows = []
    for i, ep in enumerate(base["episodes"]):
        op = ep["opening_regime"]
        if any(d["episodes"][i]["opening_regime"] != op for d in probes.values()):
            raise ValueError("opening features changed across probes")
        for sid in SUCCESSORS:
            gate = "all" if op["spawn_layout"] == "spread" else "off"
            if _signature(probes["spread", sid]["episodes"][i]) != _signature(
                probes[gate, sid]["episodes"][i]
            ):
                raise RuntimeError("same opening dispatch produced inconsistent outcomes or actions")
        choices = []
        for prefix, sid in OPTIONS:
            e = probes["all" if prefix else "off", sid]["episodes"][i]
            t = e["planner_telemetry"]
            choices.append(
                dict(
                    won=e["won"],
                    duration=e["ep_len"],
                    local=t["option_result"],
                    prefix_hash=t["prefix_sha256"],
                )
            )
        if any(choices[2][k] != choices[3][k] for k in ("prefix_hash", "local")):
            raise RuntimeError("successor affected the supposedly identical prefix")
        rows.append((CONTEXTS.index(context(op)), choices))
    return rows


def permute(rows, seed):
    """Shuffle context labels, never arms within a matched outcome vector."""
    rng = Random(seed)
    indices = list(range(len(rows)))
    rng.shuffle(indices)
    result = [(rows[i][0], record) for i, (_, record) in zip(indices, rows, strict=True)]
    if result == rows:
        raise ValueError("degenerate intervention")
    return result, indices


def _ratio(successes, n):
    return (
        dict(
            n=n,
            successes=successes,
            rate=round(successes / n, 5),
            ci95=[round(x, 5) for x in wilson_ci(successes, n)],
        )
        if n
        else None
    )


def _aggregate(records, idx, ref, local_only):
    arm = [r[idx] for r in records]
    local = [r["local"] for r in arm if r["local"] is not None]
    out = dict(completion=_ratio(sum(int(x["success"]) for x in local), len(local)))
    if local_only:
        return out
    n = len(arm)
    out.update(
        wins=_ratio(sum(r["won"] for r in arm), n),
        saved=sum(r[idx]["won"] > r[ref]["won"] for r in records),
        lost=sum(r[idx]["won"] < r[ref]["won"] for r in records),
        mean_duration=round(sum(r["duration"] for r in arm) / n, 3) if n else None,
        mean_prefix_steps=round(sum(r["steps"] for r in local) / len(local), 3) if local else None,
        mean_prefix_loss=round(sum(r["hp_loss"] for r in local) / len(local), 5) if local else None,
    )
    return out


def card(rows, book, local_only=False):
    ref = book.choices.index(min(book.choices))

    def stats(subset):
        return {name: _aggregate(subset, idx, ref, local_only) for idx, name in enumerate(book.choices)}

    return dict(
        reference=None if local_only else book.choices[ref],
        pooled=stats([r for _, r in rows]),
        conditional={
            label: stats([r for c, r in rows if c == idx]) for idx, label in enumerate(book.cells)
        },
    )


def interventions(rows, book, seed):
    result = dict(prior=None, local=card(rows, book, True), measured=card(rows, book))
    mappings = {}
    for i in (1, 2):
        label = f"perm_{i}"
        shuffled, indices = permute(rows, seed + i)
        value = card(shuffled, book)
        if value["pooled"] != result["measured"]["pooled"] or value in result.values():
            raise RuntimeError("invalid or duplicate permutation")
        result[label] = value
        mappings[label] = indices
    return result, mappings


def selectors(full, book):
    """Use exactly the same blinded aggregate counts as the language model."""
    names = sorted(book.choices)
    pool = {k: full["pooled"][k]["wins"] for k in names}
    prior = {k: v["successes"] / v["n"] for k, v in pool.items()}
    best = max(names, key=prior.get)
    routing = {}
    for label, metrics in full["conditional"].items():

        def score(k, metrics=metrics):
            row = metrics[k]["wins"]
            wins, n = (row["successes"], row["n"]) if row else (0, 0)
            return (wins + PSEUDO_COUNT * prior[k]) / (n + PSEUDO_COUNT)

        routing[label] = max(names, key=score)
    return {"global": book.decode(dict.fromkeys(book.cells, best)), "shrink": book.decode(routing)}


def v41_reference(probes):
    """Historical threshold algorithm, re-estimated on current dev measurements only."""
    base = probes["off", GENERAL]["episodes"]
    enabled = probes["all", GENERAL]["episodes"]
    general = probes["spread", GENERAL]["episodes"]
    specialist = probes["spread", SPECIALIST]["episodes"]

    def local_rate(minimum):
        subset = [
            ep["planner_telemetry"]
            for ep in enabled
            if ep["planner_telemetry"]["option_result"] is not None
            and ep["planner_telemetry"]["init_max_dist"] >= minimum
        ]
        return sum(t["option_result"]["success"] for t in subset) / max(1, len(subset))

    def delta(a, b, indices):
        return sum(b[i]["won"] - a[i]["won"] for i in indices) / max(1, len(indices))

    rg = dict(tier1_success_rate=local_rate(0), dist_12_plus_success=local_rate(12))
    for layout in ("spread", "compact"):
        ids = [i for i, e in enumerate(base) if context(e["opening_regime"])[0] == layout]
        rg[f"dev_marginal_{layout}_delta"] = delta(base, enabled, ids)
    deltas, counts = {}, {}
    for bucket in ALL_COMBAT_BUCKETS:
        ids = [i for i, e in enumerate(base) if context(e["opening_regime"])[1] == bucket]
        counts[bucket] = len(ids)
        deltas[bucket] = round(delta(general, specialist, ids), 4)
    evidence = dict(
        regroup=rg, combat_specialist=dict(available=True, bucket_counts=counts, bucket_deltas=deltas)
    )
    evidence["card_sha256"] = digest(evidence)
    raw = plan_from_capability_card_v41(evidence, "v41_reestimated", reset_gru_on_handover=True)
    allowed = raw["regroup"]["allowed_layouts"]
    routes = tuple((layout in allowed, raw["combat_routing"][b]) for layout, b in CONTEXTS)
    return Plan(routes, raw["regroup"]["max_dist"]), dict(card=evidence, plan=raw)
