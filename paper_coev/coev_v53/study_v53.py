"""BiCoSkill V5.3: Long-Horizon (1.01M Steps) Tree-Branched Skill Library Co-Evolution.

Extends V5.2R's strict equal-budget, zero-confound protocol to 7 rounds (1,007,048 native
environment steps) with three matched training arms starting from the exact same immutable
shared C1 controller (122,312 steps):
  1. `fixed`     : Monolithic natural-curriculum Entity-Transformer PPO (v1 -> ... -> v7)
  2. `heuristic` : Matched-information non-LLM tree-branched curriculum + Beta-Binomial shrinkage
  3. `guided`    : Full BiCoSkill — real frozen LLM (`gemini-4-neon-medium`) chooses per-round
                   parent skill (`init_from`), capability gap (`domain`), focus ratio
                   (`focused_workers` in {4, 8, 12, 16}), and context-dependent per-cell routing.

Every arm shares IDENTICAL per-round native step budgets (147,456), RNG seeds, optimizer/LR/
entropy decay schedules, KL anchor coefficient (0.015), and evaluation panels. All sealed blind
evaluations (5v5 300-ep, zero-shot 6v6 150-ep, OOD spawn 150-ep, OOD roster 150-ep) execute
strictly ONCE after ALL plans at both 417K (R3) and 1.01M (R7) milestones are frozen in
`test_lock.json`. Zero modifications to any frozen `baselines/` or `paper_coev/` files.
"""
from __future__ import annotations

import argparse
import json
import math
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np
import torch
from jsonschema import Draft202012Validator

from paper_coev.coev_v41.networks_v41 import load_v41_model, train_v41_ppo
from paper_coev.coev_v5 import llm_driver
from paper_coev.coev_v5.ledger_env import LedgerEnv
from paper_coev.coev_v5.protocol_v5 import Exclusions, FROZEN, sha
from paper_coev.coev_v5_loop.tactical_dsl import TacticalDSLRunner
from paper_coev.coev_v52.run_v52_coev_main import V52AlignedCombatEnv, V52CoordinatorRunner
from paper_coev.coev_v52b.stats import compare, effect, holm
from paper_coev.config import ROOT
from paper_coev.protocol import assert_paired, digest, save_json, validate_panel
from paper_coev.vec_env import (
    SMACv2EpisodeFactory,
    SubprocSMACVecEnv,
    classify_opening_regime,
    extract_public_step_info,
)

RUNS = ROOT / "paper_coev/runs"
V52 = RUNS / "bicoskill_v52_main_s1400"
SHARED = V52 / "shared"
C1 = SHARED / "cb_v1/model_final.pt"
BC_CKPT = SHARED / "dsl_bc/model_final.pt"
DSL_JSON = V52 / "llm_only_dsl.json"
INIT_D0_JSON = V52 / "init_P0_D0.json"

DIR = RUNS / "bicoskill_v53_1m_s1530"
LOCK = DIR / "test_lock.json"
MODEL = "gemini-4-neon-medium"
CPU = torch.device("cpu")

CELLS = ("compact_balanced", "compact_melee", "spread_balanced", "spread_melee")
DOMAINS = (
    "all",
    "spread",
    "compact",
    "balanced",
    "melee",
    "with_rare",
    "no_rare",
    *CELLS,
)
ARMS = ("fixed", "heuristic", "guided")
MILESTONE_ROUNDS = (3, 7)  # R3 = 417,224 steps (~400K); R7 = 1,007,048 steps (~1.01M)

# Exact matched 6-round continuation schedule from shared C1 (122,312 steps):
# Smooth decay prevents late-round entropy shock; 100% identical across all 3 arms!
SHARED_C1_STEPS = 122_312
ROUND_STEPS = 147_456  # 72 PPO updates * 16 envs * 128 rollout_len
ROUNDS: Dict[int, Dict[str, Any]] = {
    2: dict(steps=ROUND_STEPS, seed=15302031, actor_lr=2.4e-4, actor_lr_end=1.4e-4, critic_lr=6.0e-4, critic_lr_end=3.5e-4, ent_start=0.0050, ent_end=0.0025, clip_eps=0.15, target_kl=0.025),
    3: dict(steps=ROUND_STEPS, seed=15303031, actor_lr=1.8e-4, actor_lr_end=1.0e-4, critic_lr=4.5e-4, critic_lr_end=2.5e-4, ent_start=0.0035, ent_end=0.0018, clip_eps=0.15, target_kl=0.025),
    4: dict(steps=ROUND_STEPS, seed=15304031, actor_lr=1.4e-4, actor_lr_end=7.0e-5, critic_lr=3.5e-4, critic_lr_end=1.8e-4, ent_start=0.0025, ent_end=0.0012, clip_eps=0.13, target_kl=0.022),
    5: dict(steps=ROUND_STEPS, seed=15305031, actor_lr=1.1e-4, actor_lr_end=5.0e-5, critic_lr=2.8e-4, critic_lr_end=1.4e-4, ent_start=0.0018, ent_end=0.0008, clip_eps=0.12, target_kl=0.020),
    6: dict(steps=ROUND_STEPS, seed=15306031, actor_lr=8.5e-5, actor_lr_end=3.5e-5, critic_lr=2.2e-4, critic_lr_end=1.0e-4, ent_start=0.0012, ent_end=0.0005, clip_eps=0.11, target_kl=0.018),
    7: dict(steps=ROUND_STEPS, seed=15307031, actor_lr=6.5e-5, actor_lr_end=2.0e-5, critic_lr=1.6e-4, critic_lr_end=6.0e-5, ent_start=0.0008, ent_end=0.0003, clip_eps=0.10, target_kl=0.016),
}

PRIMARY_TESTS_R7 = [
    ("guided_r7_route", "fixed_r7_route"),
    ("guided_r7_route", "fixed_r7_latest"),
    ("guided_r7_route", "guided_r7_latest"),
    ("guided_r7_route", "guided_r7_global_best"),
    ("guided_r7_route", "heuristic_r7_route"),
]

PROTOCOL = dict(
    name="BiCoSkill_V5.3_1M_TreeBranched_CoEvolution",
    population="fresh in-distribution Protoss 5v5, plus zero-shot 6v6, OOD spawn, and OOD roster",
    parent="Immutable V5.2 shared C1 (122,312 steps: DSL-BC + general cb_v1).",
    rounds=ROUNDS,
    total_steps_r3=SHARED_C1_STEPS + 2 * ROUND_STEPS,
    total_steps_r7=SHARED_C1_STEPS + 6 * ROUND_STEPS,
    arms=dict(
        fixed="Sequential natural curriculum (init_from=v_{r-1}, domain=all, focused_workers=0). Retains v1..v7.",
        heuristic="Matched-information non-LLM co-evolution: Beta-Binomial shrinkage (m=10) router + deterministic worst-loss-gap cell focus (12/16 workers) branching from best parent for that cell.",
        guided="Real frozen LLM (gemini-4-neon-medium, zero tools) chooses init_from in {v1..v_{r-1}}, target domain, focused_workers in {4,8,12,16}, and per-cell routing over retained {v1..v_r}.",
    ),
    dev_panel="200 fresh disjoint openings reused strictly within development (each unique model evaluated once).",
    blind_panels="Strictly sealed until test_lock.json freezes ALL plans at R3 (417K) and R7 (1.01M): blind_test_300 (5v5), blind_6v6_150, blind_ood_spawn_150, blind_ood_roster_150.",
    cells=CELLS,
    domains=DOMAINS,
    model=MODEL,
    primary_r7=PRIMARY_TESTS_R7,
)


def require(ok: bool, msg: str) -> None:
    if not ok:
        raise ValueError(msg)


def read(p: Path) -> Any:
    return json.loads(Path(p).read_text(encoding="utf-8"))


def wilson_ci(wins: int, n: int, z: float = 1.959963984540054) -> Tuple[float, float]:
    if n <= 0:
        return (0.0, 0.0)
    p = wins / n
    denom = 1.0 + z * z / n
    center = (p + z * z / (2.0 * n)) / denom
    half = (z * math.sqrt((p * (1.0 - p) + z * z / (4.0 * n)) / n)) / denom
    return (max(0.0, center - half), min(1.0, center + half))


def plan_none() -> Dict[str, Any]:
    return dict(
        rationale="option-off direct combat controller",
        regroup_version="none",
        regroup_on_spread=False,
        regroup_on_compact=False,
        regroup_max_dist=14,
        early_contact_handover=True,
    )


def cell(layout: str, melee: int) -> str:
    return f"{layout}_{'melee' if int(melee) >= 3 else 'balanced'}"


def ep_cell(e: Dict[str, Any]) -> str:
    o = e["opening_regime"]
    return cell(o["spawn_layout"], o["melee_count"])


def ep_has_rare(e: Dict[str, Any]) -> bool:
    o = e["opening_regime"]
    return bool(o.get("has_rare", o.get("rare_count", 0) > 0))


def spec_matches_domain(sp: Dict[str, Any], target: str) -> bool:
    if target == "all":
        return True
    xy = np.asarray(sp["ally_start_positions"], dtype=float)
    layout = "spread" if float(np.max(np.linalg.norm(xy[:, None] - xy[None, :], axis=-1))) > 5.0 else "compact"
    team = sp["ally_team"]
    m = sum(1 for x in team if x == "zealot")
    c = cell(layout, m)
    has_rare = "colossus" in team
    return target in (
        layout,
        c,
        "melee" if m >= 3 else "balanced",
        "with_rare" if has_rare else "no_rare",
    )


def obj_schema(fields: Dict[str, Any]) -> Dict[str, Any]:
    return dict(type="object", properties=fields, required=list(fields), additionalProperties=False)


def contract_schema(avail_versions: Sequence[str]) -> Dict[str, Any]:
    return obj_schema(
        dict(
            need=dict(type="string", minLength=5),
            init_from=dict(type="string", enum=list(avail_versions)),
            domain=dict(type="string", enum=list(DOMAINS)),
            focused_workers=dict(type="integer", enum=[4, 8, 12, 16]),
            expected_team_change=dict(type="string", minLength=5),
        )
    )


def route_schema(avail_versions: Sequence[str]) -> Dict[str, Any]:
    return obj_schema(
        dict(
            rationale=dict(type="string", minLength=5),
            route=obj_schema({g: dict(type="string", enum=list(avail_versions)) for g in CELLS}),
        )
    )


def load_model(path: Path, device: torch.device = CPU) -> torch.nn.Module:
    return load_v41_model(path, device)[0].eval()


def controller_path(arm: str, r: int, run_dir: Path = DIR) -> Path:
    if r == 1:
        return C1
    return run_dir / arm / f"combat_r{r}" / "model_final.pt"


def dev_eval_path(arm: str, r: int, run_dir: Path = DIR) -> Path:
    return run_dir / "dev" / ("common_r1.json" if r == 1 else f"{arm}_r{r}.json")


def candidates_generic(
    name: str,
    seed: int,
    n_cand: int,
    regime: str = "in_dist",
    n_units: int = 5,
) -> Any:
    factory = SMACv2EpisodeFactory("protoss", regime, n_units, seed)
    for i in range(n_cand):
        spec = factory.next_spec()
        reset = dict(team_gen=dict(ally_team=spec["ally_team"], enemy_team=spec["enemy_team"], id=0))
        for k in ("ally_start_positions", "enemy_start_positions"):
            reset[k] = dict(item=spec[k], id=0)
        identity = dict(
            race="protoss",
            study="bicoskill_v53",
            suite=name,
            seed=seed + i,
            geometry=spec["meta"]["spawn_kind"],
            reset_config=reset,
        )
        yield dict(**identity, case_id=digest(identity))


def build_fresh_panel(
    exclusions: Exclusions,
    name: str,
    seed: int,
    n: int,
    regime: str = "in_dist",
    n_units: int = 5,
) -> Dict[str, Any]:
    cases: List[Dict[str, Any]] = []
    for c in candidates_generic(name, seed, 60 * n, regime=regime, n_units=n_units):
        if exclusions.contains(c):
            continue
        exclusions.add(c)
        cases.append(dict(c, ep_idx=len(cases)))
        if len(cases) == n:
            break
    require(len(cases) == n, f"cannot fill panel {name}: got {len(cases)}/{n}")
    return validate_panel(
        dict(
            schema="paired-smacv2-panels-v1",
            study="bicoskill_v53",
            suite=name,
            race="protoss",
            regime=regime,
            n_units=n_units,
            seed=seed,
            n_episodes=n,
            cases=cases,
            sha256=digest(cases),
        )
    )


class TreeGuidedCombatEnv(V52AlignedCombatEnv):
    """Exact copy of V5.2R/F10 combat env; ONLY the sampling curriculum differs."""

    def __init__(self, vec: LedgerEnv, contract: Dict[str, Any], device: torch.device, choice: Dict[str, Any]):
        super().__init__(vec, plan_none(), contract, None, device)
        self.choice = dict(choice)
        self.n_sampled = 0
        self.n_in_domain = 0

    def _next_spec(self, i: int) -> Dict[str, Any]:
        target = str(self.choice["domain"])
        fw = int(self.choice["focused_workers"])
        focused = (i < fw) and (target != "all")
        for _ in range(1024):
            sp = self.factories[i].next_spec()
            hit = spec_matches_domain(sp, target)
            if (not focused) or hit:
                self.n_sampled += 1
                self.n_in_domain += int(hit)
                return sp
        raise RuntimeError(f"unsatisfied curriculum domain={target} after 1024 tries; no silent fallback")


class MultiSkillRouteRunner:
    """Selects exactly ONE retained controller per episode from step-0 public observations.

    Dynamically adapts to both 5v5 and zero-shot 6v6 team sizes via V52CoordinatorRunner.
    """

    def __init__(self, assignment: Dict[str, str], models: Dict[str, torch.nn.Module], n_envs: int, device: torch.device = CPU):
        self.assignment = dict(assignment)
        self.runners = {
            k: V52CoordinatorRunner(plan_none(), {}, models[k], n_envs, device)
            for k in sorted(set(assignment.values()))
        }
        self.which: Dict[int, str] = {}
        self.opening: Dict[int, str] = {}

    def reset_envs(self, env_indices: Sequence[int], obs_batch: np.ndarray, avail_batch: np.ndarray) -> None:
        for j, i in enumerate(env_indices):
            o, a = obs_batch[j], avail_batch[j]
            label = classify_opening_regime(extract_public_step_info(o, a, "protoss"))
            g = cell(label["spawn_layout"], label["melee_count"])
            k = self.assignment[g]
            self.which[i] = k
            self.opening[i] = g
            self.runners[k].reset_envs([i], o[None], a[None])

    def act(
        self,
        obs_batch: np.ndarray,
        avail_batch: np.ndarray,
        env_indices: Sequence[int],
        deterministic: bool = True,
    ) -> np.ndarray:
        require(deterministic, "sealed evaluation must be deterministic")
        out = np.empty(obs_batch.shape[:2], dtype=np.int64)
        for k, runner in self.runners.items():
            js = [j for j, i in enumerate(env_indices) if self.which[i] == k]
            if js:
                out[js] = runner.act(obs_batch[js], avail_batch[js], [env_indices[j] for j in js], True)
        return out

    def on_terminal(self, i: int, obs: np.ndarray, avail: Optional[np.ndarray] = None) -> None:
        self.runners[self.which[i]].on_terminal(i, obs, avail)

    def get_env_telemetry(self, i: int) -> Dict[str, Any]:
        k = self.which[i]
        return dict(self.runners[k].get_env_telemetry(i), selected_sha256=k, opening_cell=self.opening[i])


def shrink_route(dev_by_ver: Dict[str, Dict[str, Any]], prior_m: float = 10.0) -> Dict[str, str]:
    """Empirical-Bayes Beta-Binomial shrinkage per-cell router (zero LLM calls).

    For each opening cell c and version v, posterior mean is:
        score(v, c) = (wins_{v,c} + m * p_v_overall) / (n_c + m)
    Ties break by higher overall win rate, then higher version index.
    """
    versions = sorted(dev_by_ver.keys(), key=lambda x: int(x[1:]))
    ref_eps = dev_by_ver[versions[0]]["episodes"]
    cells_list = [ep_cell(e) for e in ref_eps]
    n_total = len(cells_list)
    outcomes = {v: np.asarray(dev_by_ver[v]["outcomes"], dtype=int) for v in versions}
    p_overall = {v: float(outcomes[v].mean()) for v in versions}

    route: Dict[str, str] = {}
    for g in CELLS:
        mask = np.array([c == g for c in cells_list], dtype=bool)
        n_g = int(mask.sum())
        best_v = versions[0]
        best_key = (-1.0, -1.0, -1)
        for v in versions:
            w_g = int(outcomes[v][mask].sum())
            score = (w_g + prior_m * p_overall[v]) / (n_g + prior_m)
            key_t = (round(score, 12), round(p_overall[v], 12), int(v[1:]))
            if key_t > best_key:
                best_key = key_t
                best_v = v
        route[g] = best_v
    return route


def global_best_version(dev_by_ver: Dict[str, Dict[str, Any]]) -> str:
    versions = sorted(dev_by_ver.keys(), key=lambda x: int(x[1:]))
    best_v = versions[0]
    best_key = (-1, -1)
    for v in versions:
        k = (int(dev_by_ver[v]["wins"]), int(v[1:]))
        if k > best_key:
            best_key = k
            best_v = v
    return best_v


def heuristic_choose_contract(
    r: int,
    dev_by_ver: Dict[str, Dict[str, Any]],
    current_route: Dict[str, str],
) -> Dict[str, Any]:
    """Matched-information non-LLM curriculum + parent selector.

    Selects the opening cell with the largest expected win-recovery gap (deployed losses),
    branches from the retained version with highest win rate in that cell, and focuses 12/16 workers.
    """
    versions = sorted(dev_by_ver.keys(), key=lambda x: int(x[1:]))
    ref_eps = dev_by_ver[versions[0]]["episodes"]
    cells_list = [ep_cell(e) for e in ref_eps]
    outcomes = {v: np.asarray(dev_by_ver[v]["outcomes"], dtype=int) for v in versions}
    deployed = np.array([outcomes[current_route[c]][i] for i, c in enumerate(cells_list)], dtype=int)

    # Pick cell with max deployed losses (ties: lowest win rate, then CELLS order)
    best_cell = CELLS[0]
    best_gap = (-1, -1.0, 0)
    for idx, g in enumerate(CELLS):
        mask = np.array([c == g for c in cells_list], dtype=bool)
        n_g = int(mask.sum())
        w_g = int(deployed[mask].sum())
        losses = n_g - w_g
        wr = w_g / max(1, n_g)
        cand = (losses, -round(wr, 12), -idx)
        if cand > best_gap:
            best_gap = cand
            best_cell = g

    # Pick parent version with highest win rate on best_cell (tie-break: overall wins, then newest)
    mask_bc = np.array([c == best_cell for c in cells_list], dtype=bool)
    best_parent = versions[0]
    best_pkey = (-1, -1, -1)
    for v in versions:
        pk = (int(outcomes[v][mask_bc].sum()), int(outcomes[v].sum()), int(v[1:]))
        if pk > best_pkey:
            best_pkey = pk
            best_parent = v

    return dict(
        need=f"heuristic_worst_loss_cell_{best_cell}_r{r}",
        init_from=best_parent,
        domain=best_cell,
        focused_workers=12,
        expected_team_change=f"Raise {best_cell} win rate from {best_parent} via 12/16 focused PPO.",
    )


def build_capability_card(
    dev_by_ver: Dict[str, Dict[str, Any]],
    route: Optional[Dict[str, str]] = None,
    lineage: Optional[Dict[str, Any]] = None,
    include_rare: bool = True,
) -> Dict[str, Any]:
    """Construct an exact paired Empirical Capability Card from dev_200 results."""
    versions = sorted(dev_by_ver.keys(), key=lambda x: int(x[1:]))
    latest = versions[-1]
    ref_eps = dev_by_ver[versions[0]]["episodes"]
    cells_list = [ep_cell(e) for e in ref_eps]
    rare_list = [ep_has_rare(e) for e in ref_eps]
    w = {v: np.asarray(dev_by_ver[v]["outcomes"], dtype=int) for v in versions}
    if route is not None:
        w["deployed"] = np.array([w[route[c]][i] for i, c in enumerate(cells_list)], dtype=int)
    anchor_key = "deployed" if route is not None else latest

    strata: List[str] = [*CELLS, "all"]
    if include_rare:
        strata = [*CELLS, "with_rare", "no_rare", "all"]

    by_group: Dict[str, Any] = {}
    for g in strata:
        if g == "all":
            mask = np.ones(len(cells_list), dtype=bool)
        elif g == "with_rare":
            mask = np.asarray(rare_list, dtype=bool)
        elif g == "no_rare":
            mask = ~np.asarray(rare_list, dtype=bool)
        else:
            mask = np.array([c == g for c in cells_list], dtype=bool)
        n_g = int(mask.sum())
        ctrls: Dict[str, Any] = {}
        for k, y in w.items():
            wins_k = int(y[mask].sum())
            diff = (y - w[anchor_key])[mask]
            ctrls[k] = dict(
                wins=wins_k,
                losses=n_g - wins_k,
                win_rate=round(wins_k / max(1, n_g), 4),
                saved_vs_ref=int((diff > 0).sum()),
                lost_vs_ref=int((diff < 0).sum()),
            )
        by_group[g] = dict(n=n_g, ref_key=anchor_key, controllers=ctrls)

    card: Dict[str, Any] = dict(by_group=by_group)
    if route is not None:
        card["current_route"] = dict(route)
    if lineage is not None:
        card["lineage"] = lineage
    return card


def ask_llm(name: str, prompt: str, schema: Dict[str, Any], run_dir: Path = DIR) -> Dict[str, Any]:
    """Audited, isolated, zero-tool LLM call with exact prompt+schema+model digest caching."""
    folder = run_dir / "calls" / name
    acc = folder / "accepted.json"
    inp_hash = digest([prompt, schema, MODEL])
    if acc.exists():
        rec = read(acc)
        require(rec["input"] == inp_hash, f"changed prompt/schema on resume for {name}")
        Draft202012Validator(schema).validate(rec["answer"])
        return rec["answer"]
    folder.mkdir(parents=True, exist_ok=True)
    attempt_idx = len(list(folder.glob("attempt_*")))
    out = folder / f"attempt_{attempt_idx:02d}"
    answer = llm_driver.request(prompt, schema, out, provider="agy", model=MODEL, timeout=360)
    Draft202012Validator(schema).validate(answer)
    save_json(acc, dict(input=inp_hash, model=MODEL, answer=answer, attempt=out.name))
    return answer


def llm_choose_contract(
    r: int,
    dev_by_ver: Dict[str, Dict[str, Any]],
    current_route: Dict[str, str],
    lineage: Dict[str, Any],
    run_dir: Path = DIR,
) -> Dict[str, Any]:
    avail = sorted(dev_by_ver.keys(), key=lambda x: int(x[1:]))
    card = build_capability_card(dev_by_ver, route=current_route, lineage=lineage, include_rare=True)
    prompt = (
        "You are the upper-level strategic planner in BiCoSkill, co-evolving a team deployment plan and "
        "a growing, version-retained decentralized skill library in SMACv2 (Protoss 5v5, original distribution). "
        "All previously learned skills in the library remain permanently retained and callable per public opening "
        "group (compact_balanced, compact_melee, spread_balanced, spread_melee). "
        "In this round, PPO will train ONE new skill controller initialized from your chosen `init_from` skill "
        "(tree branching is allowed: you do NOT have to continue from the latest version if another retained skill "
        "is a stronger parent for your target gap!). "
        "You choose `focused_workers` in {4, 8, 12, 16} out of 16 workers to sample `domain`; the remaining workers "
        "sample the natural distribution (`all` means all 16 sample naturally). Choosing `focused_workers=16` on a "
        "specific bottleneck cell (e.g., spread_balanced or compact_balanced) builds a dedicated specialist WITHOUT "
        "degrading other cells, because other cells can continue routing to their own strongest retained skills! "
        "Definitions: balanced = 0-2 zealots, melee = 3-5 zealots, with_rare = >=1 colossus, "
        "spread = max pairwise initial ally distance > 5. "
        "Inspect the exact 200-episode paired development Capability Card, identify where the current deployed route "
        "still suffers the highest recoverable losses, choose `init_from`, `domain`, and `focused_workers` to "
        "maximize the combined team win rate of the routed library across this and remaining rounds. "
        "Output JSON only. No tools, files, commands, history, or web.\n"
        + json.dumps(
            dict(
                round=r,
                total_rounds=7,
                remaining_rounds_after_this=7 - r,
                steps_this_round=ROUNDS[r]["steps"],
                feedback=card,
            ),
            sort_keys=True,
        )
    )
    return ask_llm(f"contract_r{r}", prompt, contract_schema(avail), run_dir=run_dir)


def llm_choose_route(
    arm: str,
    r: int,
    dev_by_ver: Dict[str, Dict[str, Any]],
    run_dir: Path = DIR,
) -> Dict[str, Any]:
    """Anonymous capability-grounded per-cell routing (identical prompt for fixed & guided)."""
    avail = sorted(dev_by_ver.keys(), key=lambda x: int(x[1:]))
    card = build_capability_card(dev_by_ver, route=None, lineage=None, include_rare=False)
    prompt = (
        "You direct a cooperative team in SMACv2 (Protoss 5v5). Select exactly one retained skill controller "
        "from the library for each of the four public opening groups (compact_balanced, compact_melee, "
        "spread_balanced, spread_melee) to maximize full-episode win rate on independent unseen games from the "
        "same distribution. Use ONLY the supplied 200-episode paired development measurements. All controllers "
        "were evaluated on the exact same 200 episodes. Higher version indices mean later training, NOT "
        "necessarily higher ability in every cell; different cells may benefit from different specialized skills. "
        "Account for finite-sample uncertainty (each cell has ~40-60 episodes): prefer a cell-specific specialist "
        "when it has a clear paired edge (`saved_vs_ref > lost_vs_ref`) rather than chasing 1-win noise. "
        "Output JSON only. No tools, files, commands, history, or web.\n"
        + json.dumps(dict(round=r, available_versions=avail, measurements=card["by_group"]), sort_keys=True)
    )
    return ask_llm(f"route_{arm}_r{r}", prompt, route_schema(avail), run_dir=run_dir)


def check_inputs() -> Dict[str, str]:
    for f, h in FROZEN.items():
        require(sha(f) == h, f"frozen input drifted: {f}")
    paths = [
        C1,
        BC_CKPT,
        DSL_JSON,
        INIT_D0_JSON,
        Path(__file__),
        ROOT / "paper_coev/coev_v52/run_v52_coev_main.py",
        ROOT / "paper_coev/coev_v41/networks_v41.py",
        ROOT / "paper_coev/coev_v5/ledger_env.py",
        ROOT / "paper_coev/coev_v5/llm_driver.py",
        ROOT / "paper_coev/protocol.py",
    ]
    for p in paths:
        require(p.exists(), f"missing required input: {p}")
    return {str(p): sha(p) for p in paths}


def prepare_study(run_dir: Path = DIR, execute: bool = True) -> Dict[str, Any]:
    require(not run_dir.exists(), f"refuse to overwrite existing study dir: {run_dir}")
    ex = Exclusions.historical()
    panels = {
        "dev_200": build_fresh_panel(ex, "v53_dev_measure_200", 15300000, 200, regime="in_dist", n_units=5),
        "blind_300": build_fresh_panel(ex, "v53_blind_test_300", 15350000, 300, regime="in_dist", n_units=5),
        "blind_6v6_150": build_fresh_panel(ex, "v53_blind_6v6_150", 15360000, 150, regime="in_dist", n_units=6),
        "ood_spawn_150": build_fresh_panel(ex, "v53_ood_spawn_150", 15370000, 150, regime="ood_spawn", n_units=5),
        "ood_roster_150": build_fresh_panel(ex, "v53_ood_roster_150", 15380000, 150, regime="ood_roster", n_units=5),
    }
    in_hashes = check_inputs()
    # Smoke-verify shared checkpoints load cleanly on CPU
    load_model(C1, CPU)
    load_model(BC_CKPT, CPU)
    frozen = dict(
        protocol=PROTOCOL,
        history_excluded_count=len(ex.files),
        history=ex.files,
        inputs=in_hashes,
        panels={k: p["sha256"] for k, p in panels.items()},
    )
    print("V5.3 preflight OK:", {k: (p["n_episodes"], p["sha256"][:12]) for k, p in panels.items()}, flush=True)
    if execute:
        run_dir.mkdir(parents=True, exist_ok=False)
        save_json(run_dir / "protocol.json", frozen)
        for k, p in panels.items():
            save_json(run_dir / "panels" / f"{k}.json", p)
    return frozen


def verify_study(run_dir: Path = DIR) -> Dict[str, Any]:
    rec = read(run_dir / "protocol.json")
    require(rec["inputs"] == check_inputs(), "input checksum drift detected")
    require(digest(rec["protocol"]) == digest(PROTOCOL), "protocol drift detected")
    for k, h in rec["panels"].items():
        p = validate_panel(read(run_dir / "panels" / f"{k}.json"))
        require(p["sha256"] == h, f"panel changed: {k}")
    return rec


def eval_single_controller_on_panel(
    vec: LedgerEnv,
    panel: Dict[str, Any],
    model_path: Path,
    column: str = "dev_eval",
) -> Dict[str, Any]:
    model = load_model(model_path, CPU)
    runner = V52CoordinatorRunner(plan_none(), {}, model, vec.n_envs, CPU)
    data = vec.evaluate_panel(panel, runner, column=column)
    assert_paired(data, data)
    require(data["panel_sha256"] == panel["sha256"] and len(data["episodes"]) == len(panel["cases"]), "eval mismatch")
    require(data["outcomes"] == [int(e["won"]) for e in data["episodes"]], "outcome mismatch")
    data["model_sha256"] = sha(model_path)
    return data


def ensure_dev_common_r1(workers: int = 16, run_dir: Path = DIR) -> Dict[str, Any]:
    out = dev_eval_path("fixed", 1, run_dir)
    if out.exists():
        d = read(out)
        require(d["model_sha256"] == sha(C1), "C1 dev drift")
        return d
    panel = read(run_dir / "panels/dev_200.json")
    vec = LedgerEnv(workers, run_dir / "native_dev_common_r1", 15310000)
    try:
        d = eval_single_controller_on_panel(vec, panel, C1, column="dev_eval")
        save_json(out, d)
        save_json(run_dir / "native_dev_common_r1/steps.json", vec.counts())
        print(f"[V5.3 dev_200] common_r1 (C1): {d['wins']}/{d['n']} ({d['win_rate']*100:.1f}%)", flush=True)
        return d
    finally:
        vec.close()


def train_round(
    arm: str,
    r: int,
    choice: Dict[str, Any],
    device: torch.device,
    workers: int = 16,
    run_dir: Path = DIR,
) -> Dict[str, Any]:
    verify_study(run_dir)
    require(not (run_dir / "test_lock.json").exists(), "cannot train after test lock")
    cfg = ROUNDS[r]
    parent_ver = str(choice["init_from"])
    parent_r = int(parent_ver[1:])
    require(1 <= parent_r < r, f"invalid init_from {parent_ver} for round {r}")
    parent_ckpt = controller_path(arm, parent_r, run_dir)
    require(parent_ckpt.exists(), f"missing parent checkpoint: {parent_ckpt}")

    out_dir = controller_path(arm, r, run_dir).parent
    receipt_p = out_dir / "receipt.json"
    if receipt_p.exists():
        rec = read(receipt_p)
        require(rec["final"] == sha(out_dir / "model_final.pt"), f"drift on {arm} r{r}")
        require(rec["ledger"]["combat"] == cfg["steps"] == sum(rec["ledger"].values()), "step count drift")
        return rec

    require(not out_dir.exists(), f"partial dir without receipt exists: {out_dir}")
    print(
        f"[V5.3 TRAIN] arm={arm} r={r} steps={cfg['steps']} init={parent_ver} "
        f"domain={choice['domain']} fw={choice['focused_workers']} lr={cfg['actor_lr']}->{cfg['actor_lr_end']}",
        flush=True,
    )
    d0 = read(INIT_D0_JSON)["contract"]
    vec = LedgerEnv(workers, run_dir / f"native_train_{arm}_r{r}", 15320000 + r * 100 + ARMS.index(arm) * 10)
    t0 = time.monotonic()
    try:
        env = TreeGuidedCombatEnv(vec, d0, device, choice)
        train_v41_ppo(
            env,
            out_dir,
            f"{arm}_r{r}",
            total_env_steps=cfg["steps"],
            regime="in_dist",
            seed=cfg["seed"],
            device=device,
            init_ckpt=parent_ckpt,
            ref_ckpt=parent_ckpt,
            override_logit_scale=1.0,
            kl_coef_start=0.015,
            kl_end_frac=0.25,
            entropy_coef_start=cfg["ent_start"],
            entropy_coef_end=cfg["ent_end"],
            actor_lr=cfg["actor_lr"],
            actor_lr_end=cfg["actor_lr_end"],
            critic_lr=cfg["critic_lr"],
            critic_lr_end=cfg["critic_lr_end"],
            clip_eps=cfg["clip_eps"],
            target_kl=cfg["target_kl"],
            rollout_len=128,
            chunk_len=16,
            ppo_epochs=5,
            num_mini_batch=2,
            warmup_critic_updates=3,
            log_interval_updates=12,
            contract_meta=choice,
        )
        ledger = vec.counts()
        require(ledger["combat"] == cfg["steps"] == sum(ledger.values()), f"step mismatch: {ledger}")
        rec = dict(
            arm=arm,
            round=r,
            ledger=ledger,
            seed=cfg["seed"],
            init_from=parent_ver,
            init_sha=sha(parent_ckpt),
            final=sha(out_dir / "model_final.pt"),
            sampled_episodes=env.n_sampled,
            in_domain_episodes=env.n_in_domain,
            choice=choice,
            wall_clock_sec=round(time.monotonic() - t0, 1),
        )
        save_json(receipt_p, rec)
        return rec
    finally:
        vec.close()


def ensure_dev_round(arm: str, r: int, workers: int = 16, run_dir: Path = DIR) -> Dict[str, Any]:
    out = dev_eval_path(arm, r, run_dir)
    ckpt = controller_path(arm, r, run_dir)
    require(ckpt.exists(), f"missing ckpt for dev eval: {ckpt}")
    if out.exists():
        d = read(out)
        require(d["model_sha256"] == sha(ckpt), f"dev eval drift on {arm} r{r}")
        return d
    panel = read(run_dir / "panels/dev_200.json")
    vec = LedgerEnv(workers, run_dir / f"native_dev_{arm}_r{r}", 15330000 + r * 100 + ARMS.index(arm) * 10)
    try:
        d = eval_single_controller_on_panel(vec, panel, ckpt, column="dev_eval")
        assert_paired(read(dev_eval_path(arm, 1, run_dir)), d)
        save_json(out, d)
        save_json(run_dir / f"native_dev_{arm}_r{r}/steps.json", vec.counts())
        print(f"[V5.3 dev_200] {arm}_r{r}: {d['wins']}/{d['n']} ({d['win_rate']*100:.1f}%)", flush=True)
        return d
    finally:
        vec.close()


def load_dev_library(arm: str, max_r: int, run_dir: Path = DIR) -> Dict[str, Dict[str, Any]]:
    d: Dict[str, Dict[str, Any]] = {}
    for i in range(1, max_r + 1):
        rec = read(dev_eval_path(arm, i, run_dir))
        require(rec["model_sha256"] == sha(controller_path(arm, i, run_dir)), f"dev model drift {arm} r{i}")
        if d:
            assert_paired(d["v1"], rec)
        d[f"v{i}"] = rec
    return d


def load_lineage(arm: str, max_r: int, run_dir: Path = DIR) -> Dict[str, Any]:
    lin: Dict[str, Any] = {"v1": dict(init_from="shared_bc", domain="all", focused_workers=0)}
    for i in range(2, max_r + 1):
        rec = read(controller_path(arm, i, run_dir).parent / "receipt.json")
        ch = rec["choice"]
        lin[f"v{i}"] = dict(
            init_from=ch["init_from"],
            domain=ch["domain"],
            focused_workers=ch["focused_workers"],
        )
    return lin


def dev_routed_wins(dev_by_ver: Dict[str, Dict[str, Any]], route: Dict[str, str]) -> Tuple[int, int]:
    ref_eps = dev_by_ver["v1"]["episodes"]
    cells_list = [ep_cell(e) for e in ref_eps]
    w = sum(int(dev_by_ver[route[c]]["outcomes"][i]) for i, c in enumerate(cells_list))
    return w, len(cells_list)


def run_arm_development(arm: str, device: torch.device, workers: int = 16, run_dir: Path = DIR) -> None:
    """Run all 6 rounds (R2..R7) + dev_200 measurements + decisions for one equal-budget arm."""
    verify_study(run_dir)
    ensure_dev_common_r1(workers=workers, run_dir=run_dir)
    dec_dir = run_dir / "decisions"
    dec_dir.mkdir(parents=True, exist_ok=True)

    current_route = dict.fromkeys(CELLS, "v1")
    for r in range(2, 8):
        dev_prev = load_dev_library(arm, r - 1, run_dir)
        lin_prev = load_lineage(arm, r - 1, run_dir)

        if arm == "fixed":
            choice = dict(
                need=f"fixed_natural_curriculum_r{r}",
                init_from=f"v{r - 1}",
                domain="all",
                focused_workers=0,
                expected_team_change="Standard monolithic PPO continuation on natural distribution.",
            )
        elif arm == "heuristic":
            choice = heuristic_choose_contract(r, dev_prev, current_route)
        elif arm == "guided":
            choice = llm_choose_contract(r, dev_prev, current_route, lin_prev, run_dir=run_dir)
        else:
            raise ValueError(f"unknown arm {arm}")

        save_json(dec_dir / f"contract_{arm}_r{r}.json", choice)
        train_round(arm, r, choice, device=device, workers=workers, run_dir=run_dir)
        ensure_dev_round(arm, r, workers=workers, run_dir=run_dir)

        dev_now = load_dev_library(arm, r, run_dir)
        if arm == "fixed":
            # Only call LLM route at milestone rounds R3 (417K) and R7 (1.01M) for fixed_route
            if r in MILESTONE_ROUNDS:
                ans = llm_choose_route(arm, r, dev_now, run_dir=run_dir)
                current_route = ans["route"]
                rw, rn = dev_routed_wins(dev_now, current_route)
                save_json(
                    dec_dir / f"route_{arm}_r{r}.json",
                    dict(selection=ans, dev_routed_wins=rw, dev_n=rn, global_best=global_best_version(dev_now)),
                )
                print(f"[V5.3 ROUTE] {arm}_r{r}: {current_route} -> dev {rw}/{rn} ({rw/rn*100:.1f}%)", flush=True)
        elif arm == "heuristic":
            current_route = shrink_route(dev_now, prior_m=10.0)
            rw, rn = dev_routed_wins(dev_now, current_route)
            save_json(
                dec_dir / f"route_{arm}_r{r}.json",
                dict(
                    selection=dict(rationale="empirical_bayes_shrinkage_m10", route=current_route),
                    dev_routed_wins=rw,
                    dev_n=rn,
                    global_best=global_best_version(dev_now),
                ),
            )
            print(f"[V5.3 ROUTE] {arm}_r{r}: {current_route} -> dev {rw}/{rn} ({rw/rn*100:.1f}%)", flush=True)
        elif arm == "guided":
            ans = llm_choose_route(arm, r, dev_now, run_dir=run_dir)
            current_route = ans["route"]
            rw, rn = dev_routed_wins(dev_now, current_route)
            sh = shrink_route(dev_now, prior_m=10.0)
            sh_w, _ = dev_routed_wins(dev_now, sh)
            save_json(
                dec_dir / f"route_{arm}_r{r}.json",
                dict(
                    selection=ans,
                    dev_routed_wins=rw,
                    dev_n=rn,
                    shrink_route=sh,
                    dev_shrink_wins=sh_w,
                    global_best=global_best_version(dev_now),
                ),
            )
            print(
                f"[V5.3 ROUTE] {arm}_r{r}: {current_route} -> dev {rw}/{rn} ({rw/rn*100:.1f}%) "
                f"[shrink={sh_w}/{rn}, latest={dev_now[f'v{r}']['wins']}/{rn}]",
                flush=True,
            )

    write_dev_progress_report(run_dir)


def build_lock_record(run_dir: Path = DIR) -> Dict[str, Any]:
    """Assemble ALL frozen policies (R3@417K + R7@1.01M + shared anchors) prior to blind testing."""
    rec_proto = verify_study(run_dir)
    weights: Dict[str, str] = {}
    plans: Dict[str, Dict[str, str]] = {}
    evidence: Dict[str, str] = {}

    def _reg_w(p: Path) -> str:
        h = sha(p)
        weights.setdefault(h, str(p))
        return h

    # Shared anchors
    bc_h = _reg_w(BC_CKPT)
    c1_h = _reg_w(C1)
    plans["llm_bc"] = dict.fromkeys(CELLS, bc_h)
    plans["shared_r1"] = dict.fromkeys(CELLS, c1_h)

    for arm in ARMS:
        for r in range(2, 8):
            ckpt = controller_path(arm, r, run_dir)
            rec_path = ckpt.parent / "receipt.json"
            require(ckpt.exists() and rec_path.exists(), f"incomplete training: {arm} r{r}")
            rec = read(rec_path)
            require(rec["final"] == sha(ckpt), f"final sha drift {arm} r{r}")
            require(rec["ledger"]["combat"] == ROUNDS[r]["steps"] == sum(rec["ledger"].values()), f"steps drift {arm} r{r}")
            _reg_w(ckpt)
            dp = dev_eval_path(arm, r, run_dir)
            require(read(dp)["model_sha256"] == sha(ckpt), f"dev drift {arm} r{r}")
            evidence[str(dp)] = sha(dp)
            evidence[str(rec_path)] = sha(rec_path)

        for ms in MILESTONE_ROUNDS:
            dev_ms = load_dev_library(arm, ms, run_dir)
            latest_h = _reg_w(controller_path(arm, ms, run_dir))
            gb_v = global_best_version(dev_ms)
            gb_h = _reg_w(controller_path(arm, int(gb_v[1:]), run_dir))

            route_file = run_dir / "decisions" / f"route_{arm}_r{ms}.json"
            require(route_file.exists(), f"missing route decision: {route_file}")
            evidence[str(route_file)] = sha(route_file)
            route_map = read(route_file)["selection"]["route"]
            require(set(route_map.keys()) == set(CELLS), f"bad route keys {arm} r{ms}")
            valid_vs = {f"v{i}" for i in range(1, ms + 1)}
            require(set(route_map.values()) <= valid_vs, f"out-of-range version in {arm} r{ms}")

            if arm in ("fixed", "guided"):
                acc_p = run_dir / "calls" / f"route_{arm}_r{ms}" / "accepted.json"
                require(read(acc_p)["answer"] == read(route_file)["selection"], f"LLM route mismatch {arm} r{ms}")
                evidence[str(acc_p)] = sha(acc_p)

            plans[f"{arm}_r{ms}_latest"] = dict.fromkeys(CELLS, latest_h)
            plans[f"{arm}_r{ms}_global_best"] = dict.fromkeys(CELLS, gb_h)
            plans[f"{arm}_r{ms}_route"] = {
                g: _reg_w(controller_path(arm, int(v[1:]), run_dir)) for g, v in route_map.items()
            }
            if arm == "guided" and ms == 7:
                sh_map = shrink_route(dev_ms, prior_m=10.0)
                plans["guided_r7_shrink"] = {
                    g: _reg_w(controller_path(arm, int(v[1:]), run_dir)) for g, v in sh_map.items()
                }

    # Deduplicate identical executable plans so identical policies run ONCE on SC2
    seen: Dict[str, str] = {}
    source: Dict[str, str] = {}
    for label in sorted(plans.keys()):
        sig = digest(plans[label])
        source[label] = seen.setdefault(sig, label)

    evidence[str(Path(__file__))] = sha(Path(__file__))
    evidence[str(run_dir / "protocol.json")] = sha(run_dir / "protocol.json")
    return dict(
        plans=plans,
        weights=weights,
        source=source,
        evidence=evidence,
        panels=rec_proto["panels"],
        primary_r7=PRIMARY_TESTS_R7,
        dsl_sha256=sha(DSL_JSON),
    )


def freeze_plans(run_dir: Path = DIR) -> Dict[str, Any]:
    lock_p = run_dir / "test_lock.json"
    if lock_p.exists():
        rec = read(lock_p)
        require(digest(rec) == digest(build_lock_record(run_dir)), "post-freeze tamper detected")
        print(f"[V5.3 LOCK] verified existing lock sha={sha(lock_p)[:12]}", flush=True)
        return rec
    require(not (run_dir / "blind").exists(), "blind directory exists before freeze")
    rec = json.loads(json.dumps(build_lock_record(run_dir)))
    with lock_p.open("x", encoding="utf-8") as f:
        json.dump(rec, f, indent=2, sort_keys=True)
    print(
        f"[V5.3 LOCK] FROZEN {len(rec['plans'])} plans ({len(set(rec['source'].values()))} unique) "
        f"sha={sha(lock_p)[:12]}",
        flush=True,
    )
    return rec


def _load_locked(run_dir: Path = DIR) -> Dict[str, Any]:
    lock_p = run_dir / "test_lock.json"
    require(lock_p.exists(), "must freeze plans before blind evaluation")
    rec = read(lock_p)
    require(digest(rec) == digest(build_lock_record(run_dir)), "post-freeze drift detected")
    return rec


def run_sealed_blind_suite(workers: int = 16, run_dir: Path = DIR) -> None:
    """Execute once-only sealed evaluation on blind_300, ood_spawn_150, ood_roster_150, blind_6v6_150."""
    rec = _load_locked(run_dir)
    lock_sha = sha(run_dir / "test_lock.json")
    dsl_prog = read(DSL_JSON)
    models = {h: load_model(Path(p), CPU) for h, p in rec["weights"].items()}

    blind_dir = run_dir / "blind"
    blind_dir.mkdir(parents=True, exist_ok=True)

    # 1. Main 5v5 Sealed Panels (`blind_300`, `ood_spawn_150`, `ood_roster_150`) via LedgerEnv
    unique_all = sorted(set(rec["source"].values()))
    ood_targets = [
        "fixed_r7_latest",
        "fixed_r7_route",
        "heuristic_r7_route",
        "guided_r7_latest",
        "guided_r7_global_best",
        "guided_r7_route",
    ]
    ood_unique = sorted({rec["source"][k] for k in ood_targets})

    panel_jobs = [
        ("blind_300", True, unique_all),
        ("ood_spawn_150", True, ood_unique),
        ("ood_roster_150", True, ood_unique),
    ]
    blind_log_idx = len(list(run_dir.glob("native_blind_5v5_*")))
    blind_native_dir = run_dir / f"native_blind_5v5_{blind_log_idx:02d}"
    vec = LedgerEnv(workers, blind_native_dir, 15390000 + blind_log_idx * 100)
    try:
        for pkey, include_dsl, labels in panel_jobs:
            panel = validate_panel(read(run_dir / "panels" / f"{pkey}.json"))
            require(panel["sha256"] == rec["panels"][pkey], f"panel drift: {pkey}")
            p_out = blind_dir / pkey
            p_out.mkdir(exist_ok=True)

            if include_dsl:
                dsl_out = p_out / "llm_only_dsl.json"
                if not dsl_out.exists():
                    d = vec.evaluate_panel(panel, TacticalDSLRunner(dsl_prog, "protoss", workers), column="test_eval")
                    assert_paired(d, d)
                    d["lock_sha256"] = lock_sha
                    save_json(dsl_out, d)
                    print(f"[V5.3 {pkey}] llm_only_dsl: {d['wins']}/{d['n']} ({d['win_rate']*100:.1f}%)", flush=True)

            for k in labels:
                out_f = p_out / f"{k}.json"
                if out_f.exists():
                    continue
                runner = MultiSkillRouteRunner(rec["plans"][k], models, workers, CPU)
                d = vec.evaluate_panel(panel, runner, column="test_eval")
                assert_paired(d, d)
                require(d["panel_sha256"] == panel["sha256"] and len(d["episodes"]) == panel["n_episodes"], "incomplete")
                d["lock_sha256"] = lock_sha
                save_json(out_f, d)
                print(f"[V5.3 {pkey}] {k}: {d['wins']}/{d['n']} ({d['win_rate']*100:.1f}%)", flush=True)
        save_json(blind_native_dir / "steps.json", vec.counts())
    finally:
        vec.close()

    # 2. Zero-Shot 6v6 Scale Transfer (`blind_6v6_150`) via SubprocSMACVecEnv(n_units=6)
    panel6 = validate_panel(read(run_dir / "panels/blind_6v6_150.json"))
    require(panel6["sha256"] == rec["panels"]["blind_6v6_150"], "panel drift: blind_6v6_150")
    p6_out = blind_dir / "blind_6v6_150"
    p6_out.mkdir(exist_ok=True)
    w6 = min(12, workers)
    vec6 = SubprocSMACVecEnv(n_envs=w6, race="protoss", regime="in_dist", n_units=6, base_seed=15395000)
    try:
        dsl6_out = p6_out / "llm_only_dsl.json"
        if not dsl6_out.exists():
            d = vec6.evaluate_panel(panel6, TacticalDSLRunner(dsl_prog, "protoss", w6), deterministic=True, strict_restart=True)
            assert_paired(d, d)
            d["lock_sha256"] = lock_sha
            save_json(dsl6_out, d)
            print(f"[V5.3 blind_6v6_150] llm_only_dsl: {d['wins']}/{d['n']} ({d['win_rate']*100:.1f}%)", flush=True)
        for k in ood_unique:
            out_f = p6_out / f"{k}.json"
            if out_f.exists():
                continue
            runner = MultiSkillRouteRunner(rec["plans"][k], models, w6, CPU)
            d = vec6.evaluate_panel(panel6, runner, deterministic=True, strict_restart=True)
            assert_paired(d, d)
            d["lock_sha256"] = lock_sha
            save_json(out_f, d)
            print(f"[V5.3 blind_6v6_150] {k}: {d['wins']}/{d['n']} ({d['win_rate']*100:.1f}%)", flush=True)
    finally:
        vec6.close()


def write_dev_progress_report(run_dir: Path = DIR) -> None:
    """Write incremental dev_200 scaling curve across completed arms & rounds."""
    L = ["# BiCoSkill V5.3 开发阶段进度表（`dev_200`, n=200）\n"]
    L.append("| Arm | Round | Steps | `init_from` | `domain` | `fw` | Single Model (`dev_200`) | Routed Library (`dev_200`) | Route Map |")
    L.append("|---|---:|---:|---|---|---:|---:|---:|---|")
    common = dev_eval_path("fixed", 1, run_dir)
    if common.exists():
        c1 = read(common)
        L.append(f"| `shared` | R1 | 122,312 | `dsl_bc` | `all` | 0 | {c1['wins']}/200 ({c1['win_rate']*100:.1f}%) | {c1['wins']}/200 ({c1['win_rate']*100:.1f}%) | all→`v1` |")
    for arm in ARMS:
        for r in range(2, 8):
            dp = dev_eval_path(arm, r, run_dir)
            rp = controller_path(arm, r, run_dir).parent / "receipt.json"
            if not (dp.exists() and rp.exists()):
                continue
            d = read(dp)
            ch = read(rp)["choice"]
            steps_tot = SHARED_C1_STEPS + (r - 1) * ROUND_STEPS
            rf = run_dir / "decisions" / f"route_{arm}_r{r}.json"
            if rf.exists():
                rd = read(rf)
                rstr = f"**{rd['dev_routed_wins']}/200 ({rd['dev_routed_wins']/2:.1f}%)**"
                rmap = ", ".join(f"{k[:2]}{k.split('_')[1][0]}:{v}" for k, v in rd["selection"]["route"].items())
            else:
                rstr, rmap = "—", "—"
            L.append(
                f"| `{arm}` | R{r} | {steps_tot:,} | `{ch['init_from']}` | `{ch['domain']}` | {ch['focused_workers']} | "
                f"{d['wins']}/200 ({d['win_rate']*100:.1f}%) | {rstr} | `{rmap}` |"
            )
    (run_dir / "V53_DEV_PROGRESS.md").write_text("\n".join(L) + "\n", encoding="utf-8")


def analyze_and_report(run_dir: Path = DIR) -> Dict[str, Any]:
    """Full strict paired audit of sealed V5.3 results + Markdown report generation."""
    rec = _load_locked(run_dir)
    lock_sha = sha(run_dir / "test_lock.json")
    blind_dir = run_dir / "blind"
    p300 = validate_panel(read(run_dir / "panels/blind_300.json"))

    # Load all plans on blind_300 and verify strict pairing & identical-model consistency
    data300: Dict[str, Dict[str, Any]] = {}
    data300["llm_only_dsl"] = read(blind_dir / "blind_300/llm_only_dsl.json")
    for label, src_label in rec["source"].items():
        data300[label] = read(blind_dir / "blind_300" / f"{src_label}.json")

    anchor = data300["fixed_r7_latest"]
    known: Dict[Tuple[str, str], Tuple[bool, str]] = {}
    mismatches: List[List[Any]] = []
    for k, d in data300.items():
        assert_paired(anchor, d)
        require(d["lock_sha256"] == lock_sha and d["panel_sha256"] == p300["sha256"], f"lock/panel drift: {k}")
        require(len(d["episodes"]) == 300 and sum(d["outcomes"]) == d["wins"], f"length/wins mismatch: {k}")
        if k in rec["plans"]:
            for e, c in zip(d["episodes"], p300["cases"]):
                require(e["case_id"] == c["case_id"] and e["seed"] == c["seed"], f"case mismatch: {k}")
                t = e["planner_telemetry"]
                m = rec["plans"][k][ep_cell(e)]
                require(t["selected_sha256"] == m and t["opening_cell"] == ep_cell(e), f"route telemetry mismatch: {k}")
                u = (c["case_id"], m)
                trace = (bool(e["won"]), str(t["actions_sha256"]))
                if known.setdefault(u, trace) != trace:
                    mismatches.append([k, c["case_id"]])

    # Pairwise tests at R7 (1.01M) and R3 (417K)
    pairs_to_test = [
        *PRIMARY_TESTS_R7,
        ("guided_r7_route", "guided_r7_shrink"),
        ("guided_r7_route", "guided_r3_route"),
        ("guided_r7_route", "llm_only_dsl"),
        ("guided_r7_route", "llm_bc"),
        ("guided_r7_route", "shared_r1"),
        ("guided_r7_latest", "fixed_r7_latest"),
        ("guided_r7_global_best", "fixed_r7_global_best"),
        ("heuristic_r7_route", "fixed_r7_latest"),
        ("heuristic_r7_route", "fixed_r7_route"),
        ("guided_r3_route", "fixed_r3_route"),
        ("guided_r3_route", "fixed_r3_latest"),
        ("guided_r3_route", "guided_r3_latest"),
        ("guided_r3_route", "heuristic_r3_route"),
    ]
    tests: Dict[str, Any] = {}
    for a, b in pairs_to_test:
        tests[f"{a}_vs_{b}"] = compare(data300[a]["outcomes"], data300[b]["outcomes"])
    primary_holm = holm({f"{a}_vs_{b}": tests[f"{a}_vs_{b}"]["p"] for a, b in PRIMARY_TESTS_R7})
    for k, q in primary_holm.items():
        tests[k]["holm_primary_5"] = q

    # 2x2 Interaction at R7 and R3
    w300 = {k: np.asarray(d["outcomes"], dtype=int) for k, d in data300.items()}
    inter_r7 = effect(w300["guided_r7_route"] - w300["guided_r7_latest"] - w300["fixed_r7_route"] + w300["fixed_r7_latest"])
    inter_r3 = effect(w300["guided_r3_route"] - w300["guided_r3_latest"] - w300["fixed_r3_route"] + w300["fixed_r3_latest"])

    # Per-cell breakdown on blind_300
    rows_cell = [ep_cell(e) for e in anchor["episodes"]]
    by_cell: Dict[str, Any] = {}
    for g in ("all", *CELLS, "spread", "compact"):
        mask = np.array([g == "all" or x == g or x.startswith(g + "_") for x in rows_cell], dtype=bool)
        by_cell[g] = dict(
            n=int(mask.sum()),
            wins={k: int(y[mask].sum()) for k, y in w300.items()},
        )

    # Secondary sealed panels (OOD spawn, OOD roster, zero-shot 6v6)
    extra_panels: Dict[str, Dict[str, Any]] = {}
    for pkey in ("ood_spawn_150", "ood_roster_150", "blind_6v6_150"):
        pdir = blind_dir / pkey
        if not pdir.exists():
            continue
        extra_panels[pkey] = {}
        dsl_p = pdir / "llm_only_dsl.json"
        if dsl_p.exists():
            dd = read(dsl_p)
            extra_panels[pkey]["llm_only_dsl"] = dict(wins=dd["wins"], n=dd["n"], win_rate=dd["win_rate"])
        for lbl in ("fixed_r7_latest", "fixed_r7_route", "heuristic_r7_route", "guided_r7_latest", "guided_r7_global_best", "guided_r7_route"):
            src = rec["source"][lbl]
            fp = pdir / f"{src}.json"
            if fp.exists():
                dd = read(fp)
                extra_panels[pkey][lbl] = dict(wins=dd["wins"], n=dd["n"], win_rate=dd["win_rate"])

    # Compute exact step ledgers
    train_steps_by_arm = {}
    for arm in ARMS:
        tot = SHARED_C1_STEPS + sum(read(controller_path(arm, r, run_dir).parent / "receipt.json")["ledger"]["combat"] for r in range(2, 8))
        train_steps_by_arm[arm] = tot

    dev_steps_total = 0
    for sf in run_dir.glob("native_dev_*/steps.json"):
        dev_steps_total += sum(read(sf).values())
    blind_steps_total = 0
    for sf in run_dir.glob("native_blind_5v5*/steps.json"):
        blind_steps_total += sum(read(sf).values())

    # Gather LLM routing maps & lineage
    routes_summary: Dict[str, Any] = {}
    lineages: Dict[str, Any] = {}
    for arm in ARMS:
        lineages[arm] = load_lineage(arm, 7, run_dir)
        for ms in MILESTONE_ROUNDS:
            rf = run_dir / "decisions" / f"route_{arm}_r{ms}.json"
            routes_summary[f"{arm}_r{ms}"] = read(rf)["selection"]["route"]

    summary = dict(
        lock_sha256=lock_sha,
        model=MODEL,
        train_steps_by_arm=train_steps_by_arm,
        dev_eval_steps_total=dev_steps_total,
        blind_eval_5v5_steps_total=blind_steps_total,
        blind_300={k: dict(wins=d["wins"], n=d["n"], win_rate=d["win_rate"], ci95=list(wilson_ci(d["wins"], d["n"]))) for k, d in data300.items()},
        tests=tests,
        interaction_r7=inter_r7,
        interaction_r3=inter_r3,
        by_cell=by_cell,
        extra_panels=extra_panels,
        routes=routes_summary,
        lineages=lineages,
        inconsistent_same_model=mismatches,
    )
    save_json(run_dir / "v53_results.json", summary)

    # Render rich Markdown report
    def _fmt(entry: Dict[str, Any]) -> str:
        lo, hi = wilson_ci(entry["wins"], entry["n"])
        return f"**{entry['wins']}/{entry['n']} ({entry['win_rate']*100:.1f}%)** [{lo*100:.1f}–{hi*100:.1f}%]"

    def _fmt_short(d: Dict[str, Any], k: str) -> str:
        if k not in d:
            return "—"
        e = d[k]
        return f"{e['wins']}/{e['n']} (**{e['win_rate']*100:.1f}%**)"

    L: List[str] = []
    L.append("# BiCoSkill V5.3 长程树分支技能库协同演化主实验报告（1.01M 等预算，真实 `gemini-4-neon-medium`）\n")
    L.append(f"- **运行目录**：`{run_dir}`")
    L.append(f"- **冻结计划哈希**：`{lock_sha[:16]}`（同一模型逐局不一致数 = `{len(mismatches)}`）")
    L.append(f"- **等预算验证**：`fixed={train_steps_by_arm['fixed']:,}`，`heuristic={train_steps_by_arm['heuristic']:,}`，`guided={train_steps_by_arm['guided']:,}` 原生训练步（含 R1 共享 `C1=122,312`；开发评测总步 `{dev_steps_total:,}`；5v5 盲测总步 `{blind_steps_total:,}`）。\n")

    L.append("## 1. 封存盲测主表（`v53_blind_test_300` + OOD + 零样本 `6v6`）")
    L.append("| 方法 / 里程碑 | 真实训练步 | `blind_test_300` (5v5 未见) | `ood_spawn_150` | `ood_roster_150` | `blind_6v6_150` (零样本) |")
    L.append("|---|---:|---|---|---|---|")
    order_rows = [
        ("llm_only_dsl", "LLM-Only DSL (Zero-Learning)", 0),
        ("llm_bc", "Shared LLM-Prior BC", 20_096),
        ("shared_r1", "Shared R1 (`C1` Backbone)", SHARED_C1_STEPS),
        ("fixed_r3_latest", "Fixed Curriculum PPO — Latest (417K)", SHARED_C1_STEPS + 2 * ROUND_STEPS),
        ("fixed_r3_route", "Fixed Curriculum + LLM Route (417K)", SHARED_C1_STEPS + 2 * ROUND_STEPS),
        ("heuristic_r3_route", "Heuristic Non-LLM CoEv + Shrink (417K)", SHARED_C1_STEPS + 2 * ROUND_STEPS),
        ("guided_r3_latest", "BiCoSkill Guided — Latest Only (417K)", SHARED_C1_STEPS + 2 * ROUND_STEPS),
        ("guided_r3_global_best", "BiCoSkill Guided — Global Best (417K)", SHARED_C1_STEPS + 2 * ROUND_STEPS),
        ("guided_r3_route", "**BiCoSkill Full (417K Milestone)**", SHARED_C1_STEPS + 2 * ROUND_STEPS),
        ("fixed_r7_latest", "Fixed Curriculum PPO — Latest (1.01M)", SHARED_C1_STEPS + 6 * ROUND_STEPS),
        ("fixed_r7_global_best", "Fixed Curriculum — Global Best (1.01M)", SHARED_C1_STEPS + 6 * ROUND_STEPS),
        ("fixed_r7_route", "Fixed Curriculum + LLM Route (1.01M)", SHARED_C1_STEPS + 6 * ROUND_STEPS),
        ("heuristic_r7_latest", "Heuristic Non-LLM — Latest (1.01M)", SHARED_C1_STEPS + 6 * ROUND_STEPS),
        ("heuristic_r7_global_best", "Heuristic Non-LLM — Global Best (1.01M)", SHARED_C1_STEPS + 6 * ROUND_STEPS),
        ("heuristic_r7_route", "Heuristic Non-LLM CoEv + Shrink (1.01M)", SHARED_C1_STEPS + 6 * ROUND_STEPS),
        ("guided_r7_latest", "BiCoSkill Guided — Latest Only (1.01M)", SHARED_C1_STEPS + 6 * ROUND_STEPS),
        ("guided_r7_global_best", "BiCoSkill Guided — Global Best (1.01M)", SHARED_C1_STEPS + 6 * ROUND_STEPS),
        ("guided_r7_shrink", "BiCoSkill Guided + Shrink Router (1.01M)", SHARED_C1_STEPS + 6 * ROUND_STEPS),
        ("guided_r7_route", "**BiCoSkill Full Co-Evolved (1.01M)**", SHARED_C1_STEPS + 6 * ROUND_STEPS),
    ]
    sp_d = extra_panels.get("ood_spawn_150", {})
    ro_d = extra_panels.get("ood_roster_150", {})
    s6_d = extra_panels.get("blind_6v6_150", {})
    for k, lbl, st in order_rows:
        L.append(f"| {lbl} | {st:,} | {_fmt(summary['blind_300'][k])} | {_fmt_short(sp_d, k)} | {_fmt_short(ro_d, k)} | {_fmt_short(s6_d, k)} |")
    L.append("")

    L.append("## 2. 核心严格配对统计检验（`blind_test_300`, 精确 McNemar + Holm 校正 + 50K Bootstrap CI）")
    L.append("| 对比（A vs B） | 净胜（救回/丢掉） | 差值 (pp) | 95% 配对 CI (pp) | 双侧 $p$ | Holm-5 $p$ |")
    L.append("|---|---:|---:|---|---:|---:|")
    for k, t in tests.items():
        hp = f"{t['holm_primary_5']:.5g}" if "holm_primary_5" in t else "—"
        L.append(
            f"| `{k}` | `{t['net']:+d}` (`+{t['saved']}/−{t['lost']}`) | **{t['pp']:+.2f}** | "
            f"[{t['paired_ci95_pp'][0]:+.2f}, {t['paired_ci95_pp'][1]:+.2f}] | {t['p']:.5g} | {hp} |"
        )
    L.append(f"\n- **2×2 协同交互项 (1.01M)**: **{inter_r7['pp']:+.2f} pp** (net `{inter_r7['net']:+d}`, 95% CI `[{inter_r7['paired_ci95_pp'][0]:+.2f}, {inter_r7['paired_ci95_pp'][1]:+.2f}]`)")
    L.append(f"- **2×2 协同交互项 (417K)**: **{inter_r3['pp']:+.2f} pp** (net `{inter_r3['net']:+d}`, 95% CI `[{inter_r3['paired_ci95_pp'][0]:+.2f}, {inter_r3['paired_ci95_pp'][1]:+.2f}]`)\n")

    L.append("## 3. 四象限开局分桶拆解（`blind_test_300`）")
    L.append("| 开局分桶 (n) | `fixed_r7_latest` | `fixed_r7_route` | `heuristic_r7_route` | `guided_r7_global_best` | `guided_r7_route` | 最终路由选用版本 |")
    L.append("|---|---:|---:|---:|---:|---:|---|")
    gr7 = routes_summary["guided_r7"]
    for g in (*CELLS, "spread", "compact", "all"):
        bg = by_cell[g]
        n_g = bg["n"]
        ws = bg["wins"]
        sel_v = f"`{gr7[g]}`" if g in gr7 else "—"
        L.append(
            f"| `{g}` ({n_g}) | {ws['fixed_r7_latest']}/{n_g} ({ws['fixed_r7_latest']/n_g*100:.1f}%) | "
            f"{ws['fixed_r7_route']}/{n_g} ({ws['fixed_r7_route']/n_g*100:.1f}%) | "
            f"{ws['heuristic_r7_route']}/{n_g} ({ws['heuristic_r7_route']/n_g*100:.1f}%) | "
            f"{ws['guided_r7_global_best']}/{n_g} ({ws['guided_r7_global_best']/n_g*100:.1f}%) | "
            f"**{ws['guided_r7_route']}/{n_g} ({ws['guided_r7_route']/n_g*100:.1f}%)** | {sel_v} |"
        )
    L.append("")

    L.append("## 4. 真实 LLM 树分支探索轨迹（`guided` R2→R7）")
    L.append("| Round | Parent (`init_from`) | Target `domain` | Workers | `dev_200` 单版本 | `dev_200` 路由库 | 选用技能数 |")
    L.append("|---:|---|---|---:|---:|---:|---:|")
    for r in range(2, 8):
        ch = read(controller_path("guided", r, run_dir).parent / "receipt.json")["choice"]
        dv = read(dev_eval_path("guided", r, run_dir))
        rt = read(run_dir / "decisions" / f"route_guided_r{r}.json")
        n_used = len(set(rt["selection"]["route"].values()))
        L.append(
            f"| R{r} | `{ch['init_from']}` | `{ch['domain']}` | {ch['focused_workers']}/16 | "
            f"{dv['wins']}/200 ({dv['win_rate']*100:.1f}%) | **{rt['dev_routed_wins']}/200 ({rt['dev_routed_wins']/2:.1f}%)** | {n_used} |"
        )
    L.append("")

    (run_dir / "V53_REPORT.md").write_text("\n".join(L) + "\n", encoding="utf-8")
    require(not mismatches, f"identical-policy inconsistency detected: {mismatches}")
    print(f"[V5.3 REPORT] Written to {run_dir / 'V53_REPORT.md'}", flush=True)
    return summary


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument(
        "stage",
        choices=["preflight", "prepare", "fixed", "heuristic", "guided", "freeze", "blind", "report", "all"],
    )
    ap.add_argument("--workers", type=int, default=16)
    ap.add_argument("--device", default="cuda:0")
    args = ap.parse_args()
    torch.set_num_threads(1)
    dev = torch.device(args.device if (args.device != "cpu" and torch.cuda.is_available()) else "cpu")

    if args.stage == "preflight":
        prepare_study(DIR, execute=False)
    elif args.stage == "prepare":
        if not DIR.exists():
            prepare_study(DIR, execute=True)
        else:
            verify_study(DIR)
    elif args.stage in ARMS:
        run_arm_development(args.stage, device=dev, workers=args.workers, run_dir=DIR)
    elif args.stage == "freeze":
        freeze_plans(DIR)
    elif args.stage == "blind":
        run_sealed_blind_suite(workers=args.workers, run_dir=DIR)
    elif args.stage == "report":
        analyze_and_report(DIR)
    elif args.stage == "all":
        if not DIR.exists():
            prepare_study(DIR, execute=True)
        else:
            verify_study(DIR)
        for arm in ("guided", "fixed", "heuristic"):
            run_arm_development(arm, device=dev, workers=args.workers, run_dir=DIR)
        freeze_plans(DIR)
        run_sealed_blind_suite(workers=args.workers, run_dir=DIR)
        analyze_and_report(DIR)


if __name__ == "__main__":
    main()
