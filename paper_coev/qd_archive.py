"""Quality-Diversity (QD) Skill Archive, Complementarity Audit, and Equal-Token Capability Cards."""
from __future__ import annotations

import hashlib
import json
import math
from typing import Any, Dict, List, Optional, Tuple

from .vec_env import exact_mcnemar, wilson_ci


class BehaviorGridArchive:
    """Fixed 2D Behavior Descriptor grid (engage_spread x move_ratio) + full skill telemetry."""

    def __init__(self, grid_bins: Tuple[int, int] = (5, 5)):
        self.bins_x, self.bins_y = int(grid_bins[0]), int(grid_bins[1])
        self.n_cells = self.bins_x * self.bins_y
        self.skills: Dict[str, Dict[str, Any]] = {}
        self.cells: Dict[Tuple[int, int], Dict[str, Any]] = {}

    def bd_to_cell(self, bd: Dict[str, float]) -> Tuple[int, int]:
        # Scale empirical SMACv2 ranges cleanly into [0, bins-1]
        # engage_spread typically lies in [0.05, 0.70]; move_ratio in [0.05, 0.65]
        x_norm = max(0.0, min(0.9999, (float(bd.get("engage_spread", 0.0)) - 0.05) / 0.65))
        y_norm = max(0.0, min(0.9999, (float(bd.get("move_ratio", 0.0)) - 0.05) / 0.60))
        bx = int(x_norm * self.bins_x)
        by = int(y_norm * self.bins_y)
        return (bx, by)

    def add_skill(
        self,
        skill_id: str,
        eval_result: Dict[str, Any],
        ckpt_path: str,
        train_meta: Dict[str, Any],
        round_added: int = 0,
    ) -> Dict[str, Any]:
        bd = eval_result["bd_mean"]
        cell = self.bd_to_cell(bd)
        quality = float(eval_result["win_rate"])
        record = dict(
            skill_id=skill_id,
            round_added=int(round_added),
            ckpt_path=str(ckpt_path),
            cell=list(cell),
            quality=round(quality, 4),
            wins=int(eval_result["wins"]),
            n=int(eval_result["n"]),
            ci95=eval_result["ci95"],
            mean_return=eval_result["mean_return"],
            mean_len=eval_result["mean_len"],
            bd_mean=bd,
            by_regime=eval_result["by_regime"],
            by_rare=eval_result["by_rare"],
            by_melee=eval_result["by_melee"],
            outcomes=eval_result["outcomes"],
            train_meta=dict(
                regime=train_meta.get("regime", "in_dist"),
                env_steps_trained=train_meta.get("env_steps_trained", 0),
                reward_expr=train_meta.get("reward_expr"),
                init_ckpt=train_meta.get("init_ckpt"),
                contract_meta=train_meta.get("contract_meta", {}),
            ),
        )
        self.skills[skill_id] = record
        cur = self.cells.get(cell)
        if cur is None or quality > float(cur["quality"]):
            self.cells[cell] = dict(skill_id=skill_id, quality=round(quality, 4), cell=list(cell))
        return record

    def compute_qd_metrics(self, thresholds: Tuple[float, ...] = (0.45, 0.55, 0.60, 0.65)) -> Dict[str, Any]:
        """Compute standard MAP-Elites QD-Score, Qualified Coverage, Oracle Union, & Complementarity."""
        qd_score = sum(float(c["quality"]) for c in self.cells.values())
        max_wr = max((float(s["quality"]) for s in self.skills.values()), default=0.0)
        mean_wr = sum(float(s["quality"]) for s in self.skills.values()) / max(1, len(self.skills))
        coverage = {
            f"cov_ge_{int(t * 100)}": round(
                sum(1 for c in self.cells.values() if float(c["quality"]) >= t) / self.n_cells, 4
            )
            for t in thresholds
        }
        # Episode-level behavioral spread across all skills' mean BDs
        skill_ids = sorted(self.skills.keys())
        pairwise_bd_dists = []
        pairwise_comp = {}
        for i, a in enumerate(skill_ids):
            for b in skill_ids[i + 1 :]:
                bda = self.skills[a]["bd_mean"]
                bdb = self.skills[b]["bd_mean"]
                d = math.sqrt(
                    (bda["engage_spread"] - bdb["engage_spread"]) ** 2
                    + (bda["move_ratio"] - bdb["move_ratio"]) ** 2
                    + (bda["focus_conc"] - bdb["focus_conc"]) ** 2
                )
                pairwise_bd_dists.append(d)
                mc = exact_mcnemar(self.skills[a]["outcomes"], self.skills[b]["outcomes"])
                pairwise_comp[f"{a}__vs__{b}"] = dict(
                    saved_b_over_a=mc["saved"],
                    saved_a_over_b=mc["lost"],
                    net_b_minus_a=mc["net"],
                    discordant_rate=round((mc["saved"] + mc["lost"]) / max(1, mc["n"]), 4),
                    p_value=round(mc["p_value"], 4),
                    bd_l2_dist=round(d, 4),
                )

        # Oracle union win rate (upper bound of per-episode skill selection on dev)
        oracle_wins = 0
        n_eps = 0
        if skill_ids:
            n_eps = len(self.skills[skill_ids[0]]["outcomes"])
            for ep in range(n_eps):
                if any(self.skills[s]["outcomes"][ep] == 1 for s in skill_ids):
                    oracle_wins += 1
        oracle_wr = oracle_wins / max(1, n_eps)

        return dict(
            n_skills=len(self.skills),
            n_occupied_cells=len(self.cells),
            n_total_cells=self.n_cells,
            qd_score=round(qd_score, 4),
            best_skill_wr=round(max_wr, 4),
            mean_skill_wr=round(mean_wr, 4),
            oracle_union_wins=oracle_wins,
            oracle_union_wr=round(oracle_wr, 4),
            mean_pairwise_bd_l2=round(sum(pairwise_bd_dists) / max(1, len(pairwise_bd_dists)), 4),
            **coverage,
            pairwise=pairwise_comp,
        )

    def build_grounded_capability_card(
        self,
        round_id: int,
        base_skill_id: str = "S0_base",
        current_planner_eval: Optional[Dict[str, Any]] = None,
    ) -> Dict[str, Any]:
        """Build Fixed-Token-Budget Compact Grounded Capability Card (empirical evidence ONLY)."""
        base_outcomes = self.skills[base_skill_id]["outcomes"] if base_skill_id in self.skills else None
        skills_summary = {}
        for sid in sorted(self.skills.keys()):
            s = self.skills[sid]
            vs_base = None
            if base_outcomes is not None and sid != base_skill_id:
                mc = exact_mcnemar(base_outcomes, s["outcomes"])
                vs_base = dict(saved=mc["saved"], lost=mc["lost"], net=mc["net"], p=round(mc["p_value"], 4))
            # Compact per-regime empirical table
            reg_table = {}
            for reg, rv in s["by_regime"].items():
                reg_table[reg] = dict(
                    w=rv["wins"],
                    n=rv["n"],
                    wr=rv["win_rate"],
                    mdrop=rv["mean_multi_drop"],
                    wmove=rv["mean_wasted_move"],
                )
            rare_table = {k: dict(w=v["wins"], n=v["n"], wr=v["win_rate"]) for k, v in s["by_rare"].items()}
            melee_table = {k: dict(w=v["wins"], n=v["n"], wr=v["win_rate"]) for k, v in s["by_melee"].items()}
            skills_summary[sid] = dict(
                round_added=s["round_added"],
                dev_wins=s["wins"],
                dev_n=s["n"],
                dev_wr=s["quality"],
                ci95=s["ci95"],
                vs_base=vs_base,
                bd=dict(
                    spread=s["bd_mean"]["engage_spread"],
                    focus=s["bd_mean"]["focus_conc"],
                    move=s["bd_mean"]["move_ratio"],
                ),
                contract_tag=s["train_meta"].get("contract_meta", {}).get("contract_id", "base"),
                by_regime=reg_table,
                by_rare=rare_table,
                by_melee=melee_table,
            )

        planner_snap = None
        if current_planner_eval is not None:
            planner_snap = dict(
                dev_wins=current_planner_eval["wins"],
                dev_n=current_planner_eval["n"],
                dev_wr=current_planner_eval["win_rate"],
                by_regime={
                    k: dict(w=v["wins"], n=v["n"], wr=v["win_rate"], losses=v["n"] - v["wins"])
                    for k, v in current_planner_eval["by_regime"].items()
                },
            )

        card = dict(
            card_type="grounded_empirical_v1",
            round_id=int(round_id),
            base_skill_id=base_skill_id,
            qd_summary={
                k: v for k, v in self.compute_qd_metrics().items()
                if k != "pairwise"
            },
            current_planner_dev=planner_snap,
            skills=skills_summary,
        )
        raw = json.dumps(card, sort_keys=True)
        card["card_sha256"] = hashlib.sha256(raw.encode("utf-8")).hexdigest()[:16]
        card["char_len"] = len(raw)
        return card

    def build_stale_capability_card(
        self,
        round_id: int,
        base_skill_id: str = "S0_base",
        target_char_len: Optional[int] = None,
    ) -> Dict[str, Any]:
        """Build Equal-Token Stale Capability Card: contains ONLY K0 stats + qualitative skill intents.

        STRICT ANTI-LEAKAGE: Contains ZERO empirical post-training numbers (win rates, BDs,
        McNemar stats, or regime tables) for ANY skill added after Round 0!
        """
        base = self.skills.get(base_skill_id)
        base_block = None  # Stale carries no measured outcomes, including K0.

        intents = {}
        for sid in sorted(self.skills.keys()):
            s = self.skills[sid]
            cmeta = s["train_meta"].get("contract_meta", {})
            if sid == base_skill_id:
                intents[sid] = dict(
                    round_added=0,
                    intended_role="generalist_baseline",
                    intended_regime="all",
                    training_curriculum=s["train_meta"].get("regime", "in_dist"),
                    tactical_notes="Default general-purpose combat policy trained on standard distribution.",
                )
            else:
                intents[sid] = dict(
                    round_added=s["round_added"],
                    intended_role=cmeta.get("intended_role", "specialized_skill"),
                    intended_regime=cmeta.get("target_regime", "all"),
                    training_curriculum=s["train_meta"].get("regime", "in_dist"),
                    tactical_notes=cmeta.get(
                        "hypothesis",
                        "Contract-guided specialist intended for its assigned training curriculum and regime.",
                    ),
                )

        # Equal-token domain context (generic SMACv2 tactical reminders, ZERO K1 empirical measurements)
        domain_context = [
            "Compact spawns place all allied units near map center under multi-directional pressure; focus fire and rapid target elimination reduce incoming DPS.",
            "Spread spawns place allied units dispersed across the left half; regrouping before staggered engagements prevents isolated losses.",
            "Rare heavy units (Colossus/Medivac/Baneling) shift fight dynamics via splash damage or healing; protecting high-value units and avoiding clump damage improves attrition.",
            "Melee-heavy squads close distance rapidly and absorb front-line focus while ranged units benefit from continuous firing without excessive movement interruption.",
            "Without empirical post-training verification, routing relies solely on each specialist skill's declared training curriculum and qualitative tactical intent.",
        ]

        card = dict(
            card_type="stale_prior_only_v1",
            round_id=int(round_id),
            base_skill_id=base_skill_id,
            k0_reference_only=base_block,
            skill_declared_intents=intents,
            domain_prior_notes=domain_context,
        )

        # Match character/token budget closely to grounded card (strictly without leaking K1 data!)
        if target_char_len is not None:
            filler_idx = 0
            filler_pool = [
                "Prior note: maintain legal local observation boundaries and avoid unverified assumptions about hidden enemy positions.",
                "Prior note: avoid frequent mid-battle skill switching unless phase transition thresholds are clearly satisfied.",
                "Prior note: when routing by opening regime, consider spawn geometry (compact vs spread) and rare unit presence.",
                "Prior note: specialists trained on curriculum mixtures may trade off off-regime performance for targeted niche proficiency.",
                "Prior note: preserve default fallback behavior whenever a declared specialist target regime does not match opening geometry.",
            ]
            while len(json.dumps(card, sort_keys=True)) < int(target_char_len * 0.94) and filler_idx < 20:
                card["domain_prior_notes"].append(filler_pool[filler_idx % len(filler_pool)])
                filler_idx += 1

        raw = json.dumps(card, sort_keys=True)
        card["card_sha256"] = hashlib.sha256(raw.encode("utf-8")).hexdigest()[:16]
        card["char_len"] = len(raw)
        return card
