"""True Zero-Learning LLM-Only Tactical DSL (JSON-Schema constrained, no executable Python).

The frozen LLM reads ONLY the public SMACv2 Protoss 5v5 observation/action specification
and emits a single frozen JSON tactical program executed deterministically from local obs.
"""
from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence

import numpy as np
from jsonschema import Draft202012Validator

from paper_coev.coev_options.options import extract_ally_xy_vit, rally_goal_from_xy
from paper_coev.coev_v5 import llm_driver as cli
from paper_coev.config import RACE_META, UNIT_ATTRIBUTES
from paper_coev.vec_env import classify_opening_regime, extract_public_step_info, get_obs_layout


def dsl_schema() -> Dict[str, Any]:
    return {
        "type": "object",
        "properties": {
            "rationale": {"type": "string"},
            "target_priority": {
                "type": "string",
                "enum": ["lowest_hp", "lowest_hp_dist_tie", "closest", "rare_first_then_lowest_hp"],
            },
            "ranged_kite_hp_thresh": {"type": "number", "minimum": 0.10, "maximum": 0.70},
            "ranged_kite_dist_thresh": {"type": "number", "minimum": 0.15, "maximum": 0.65},
            "melee_focus_mode": {"type": "string", "enum": ["same_as_team", "closest_enemy", "lowest_hp"]},
            "opening_regroup_spread": {"type": "boolean"},
            "opening_regroup_max_steps": {"type": "integer", "minimum": 0, "maximum": 18},
            "no_enemy_move_mode": {"type": "string", "enum": ["map_center", "team_centroid_then_center"]},
        },
        "required": [
            "rationale",
            "target_priority",
            "ranged_kite_hp_thresh",
            "ranged_kite_dist_thresh",
            "melee_focus_mode",
            "opening_regroup_spread",
            "opening_regroup_max_steps",
            "no_enemy_move_mode",
        ],
        "additionalProperties": False,
    }


def propose_llm_only_dsl(
    out_dir: Path,
    provider: str = "agy",
    model: str = "gemini-4-neon-high",
) -> Dict[str, Any]:
    """Query the frozen LLM ONCE to synthesize a zero-learning JSON tactical program."""
    schema = dsl_schema()
    prompt = (
        "You are designing a zero-learning, decentralized multi-agent tactical program for "
        "SMACv2 Protoss 5v5 (unit types: Zealot melee, Stalker ranged, Colossus high-range splash). "
        "Agents observe only local features (own health+shield, relative coords, visible enemies' "
        "shootable flag, normalized distance in [0,1], relative dx/dy, health+shield, unit type, "
        "and visible allies) and legal discrete actions (move N/S/E/W or attack enemy_j). "
        "Openings vary between compact (surrounded) and spread (reflected across map). "
        "There are NO learned neural weights and NO hidden enemy state. "
        "Use only the JSON schema below to specify a frozen decentralized tactical program. "
        "No tools, files, history, commands, or web search. Output valid JSON only."
    )
    resp = cli.request(prompt, schema, out_dir, provider=provider, model=model)
    Draft202012Validator(schema).validate(resp)
    return resp


class TacticalDSLRunner:
    """Deterministic interpreter for an LLM-emitted JSON Tactical DSL (zero learned weights)."""

    def __init__(self, dsl_program: Dict[str, Any], race: str = "protoss", n_envs: int = 16):
        Draft202012Validator(dsl_schema()).validate(dsl_program)
        self.program = dict(dsl_program)
        self.race = race
        self.n_envs = int(n_envs)
        self.n_agents = 5
        self.lay = get_obs_layout(race, 5)
        meta = RACE_META[race]
        attrs = UNIT_ATTRIBUTES[race]
        self.ranged_ids = {i for i, u in enumerate(meta["unit_types"]) if attrs[u]["ranged"] == 1}
        self.rare_id = meta["unit_types"].index("colossus") if "colossus" in meta["unit_types"] else -1

        self.step_count = [0] * self.n_envs
        self.is_spread = [False] * self.n_envs
        self.rally_xy: List[Optional[np.ndarray]] = [None] * self.n_envs
        self.opening_info: List[Dict[str, Any]] = [{} for _ in range(self.n_envs)]
        self.action_hashes = [hashlib.sha256() for _ in range(self.n_envs)]

    def reset_envs(self, env_indices: Sequence[int], obs_batch: np.ndarray, avail_batch: np.ndarray) -> None:
        n_a = int(obs_batch.shape[1])
        if n_a != self.n_agents:
            self.n_agents = n_a
            self.lay = get_obs_layout(self.race, n_a)
        for b_i, w in enumerate(env_indices):
            o0 = obs_batch[b_i]
            info0 = extract_public_step_info(o0, avail_batch[b_i], self.race)
            op = classify_opening_regime(info0)
            xy, _, _ = extract_ally_xy_vit(o0, self.race)
            self.step_count[w] = 0
            self.opening_info[w] = op
            self.is_spread[w] = op["spawn_layout"] == "spread"
            self.rally_xy[w] = rally_goal_from_xy(xy)
            self.action_hashes[w] = hashlib.sha256()

    @staticmethod
    def _move_dir(dx: float, dy: float, avail_i: np.ndarray) -> Optional[int]:
        # SMAC actions: 2=N (+y), 3=S (-y), 4=E (+x), 5=W (-x)
        if abs(dx) >= abs(dy):
            prefs = [4 if dx >= 0 else 5, 2 if dy >= 0 else 3, 3 if dy >= 0 else 2, 5 if dx >= 0 else 4]
        else:
            prefs = [2 if dy >= 0 else 3, 4 if dx >= 0 else 5, 5 if dx >= 0 else 4, 3 if dy >= 0 else 2]
        for act in prefs:
            if avail_i[act] > 0.5:
                return act
        return None

    def _pick_target(self, shootable: List[int], en_i: np.ndarray, is_ranged: bool) -> int:
        mode = self.program["target_priority"] if is_ranged else self.program["melee_focus_mode"]
        if mode == "same_as_team":
            mode = self.program["target_priority"]
        has_sh = self.lay["has_shield"]
        best_j = shootable[0]
        best_key = (1e9, 1e9, 1e9)
        for j in shootable:
            dist = float(en_i[j, 1])
            hp = float(en_i[j, 4]) + (float(en_i[j, 5]) if has_sh else 0.0)
            tbits = en_i[j, 5 + has_sh : 8 + has_sh]
            is_rare = 1 if (self.rare_id >= 0 and len(tbits) > self.rare_id and tbits[self.rare_id] > 0.5) else 0
            if mode == "closest" or mode == "closest_enemy":
                key = (dist, hp, j)
            elif mode == "lowest_hp":
                key = (hp, dist, j)
            elif mode == "rare_first_then_lowest_hp":
                key = (0 if is_rare else 1, hp, dist)
            else:  # lowest_hp_dist_tie
                key = (round(hp, 2), dist, j)
            if key < best_key:
                best_key = key
                best_j = j
        return 6 + best_j

    def act(
        self,
        obs_batch: np.ndarray,
        avail_batch: np.ndarray,
        env_indices: Sequence[int],
        deterministic: bool = True,
    ) -> np.ndarray:
        k = len(env_indices)
        n = self.n_agents
        lay = self.lay
        en_s, ef = lay["enemy_start"], lay["enemy_feat"]
        own_s, has_sh = lay["own_start"], lay["has_shield"]
        out = np.zeros((k, n), dtype=np.int64)

        kite_hp = float(self.program["ranged_kite_hp_thresh"])
        kite_d = float(self.program["ranged_kite_dist_thresh"])
        use_rg = bool(self.program["opening_regroup_spread"])
        rg_steps = int(self.program["opening_regroup_max_steps"])
        no_en_mode = self.program["no_enemy_move_mode"]

        for b_i, w in enumerate(env_indices):
            obs = obs_batch[b_i]
            avail = avail_batch[b_i]
            xy, vit, alive = extract_ally_xy_vit(obs, self.race)
            en = obs[:, en_s : en_s + n * ef].reshape(n, n, ef)
            step_t = self.step_count[w]
            centroid = xy[alive].mean(axis=0) if alive.any() else np.array([16.0, 16.0])

            for i in range(n):
                av_i = avail[i]
                if av_i[0] > 0.5 and np.sum(av_i[1:]) < 0.5:
                    out[b_i, i] = 0
                    continue
                tbits = obs[i, own_s + 3 + has_sh : own_s + 6 + has_sh]
                utype = int(np.argmax(tbits)) if len(tbits) > 0 else 0
                is_ranged = utype in self.ranged_ids

                # Optional opening regroup on spread spawns before contact
                shootable = [j for j in range(n) if (6 + j) < len(av_i) and av_i[6 + j] > 0.5]
                if use_rg and self.is_spread[w] and step_t < rg_steps and not shootable and self.rally_xy[w] is not None:
                    dvec = self.rally_xy[w] - xy[i]
                    if float(np.linalg.norm(dvec)) > 2.5:
                        mv = self._move_dir(float(dvec[0]), float(dvec[1]), av_i)
                        if mv is not None:
                            out[b_i, i] = mv
                            continue

                # Find visible enemies
                vis = [j for j in range(n) if (en[i, j, 1] > 1e-6) or (en[i, j, 4] > 1e-6) or (en[i, j, 0] > 0.5)]
                if is_ranged and vit[i] < kite_hp and vis:
                    nearest = min(vis, key=lambda j: float(en[i, j, 1]))
                    if float(en[i, nearest, 1]) < kite_d:
                        mv = self._move_dir(-float(en[i, nearest, 2]), -float(en[i, nearest, 3]), av_i)
                        if mv is not None:
                            out[b_i, i] = mv
                            continue

                if shootable:
                    out[b_i, i] = self._pick_target(shootable, en[i], is_ranged)
                    continue

                if vis:
                    nearest = min(vis, key=lambda j: float(en[i, j, 1]))
                    mv = self._move_dir(float(en[i, nearest, 2]), float(en[i, nearest, 3]), av_i)
                    if mv is not None:
                        out[b_i, i] = mv
                        continue

                # No enemy visible
                if no_en_mode == "team_centroid_then_center" and float(np.linalg.norm(centroid - xy[i])) > 4.0:
                    dx, dy = float(centroid[0] - xy[i, 0]), float(centroid[1] - xy[i, 1])
                else:
                    dx, dy = 16.0 - float(xy[i, 0]), 16.0 - float(xy[i, 1])
                mv = self._move_dir(dx, dy, av_i)
                if mv is not None:
                    out[b_i, i] = mv
                else:
                    legal = np.where(av_i > 0.5)[0]
                    out[b_i, i] = int(legal[0]) if len(legal) > 0 else 1

            self.action_hashes[w].update(out[b_i].astype("uint8").tobytes())
            self.step_count[w] += 1
        return out

    def on_terminal(self, w: int, obs: np.ndarray, avail: np.ndarray) -> None:
        return None

    def get_env_telemetry(self, w: int) -> Dict[str, Any]:
        return dict(
            plan_id="llm_only_dsl",
            opening_regime=self.opening_info[w],
            step_count=int(self.step_count[w]),
            actions_sha256=self.action_hashes[w].hexdigest(),
        )
