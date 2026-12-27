"""V5 finite opening policy. Only public observations and legal action masks enter."""

from __future__ import annotations

import hashlib
from dataclasses import asdict, dataclass

import numpy as np
import torch
from torch.nn.functional import one_hot

from paper_coev.coev_options.options import extract_ally_xy_vit
from paper_coev.coev_v41.skills_v41 import combat_bucket_key
from paper_coev.coev_v41.upper_v41 import ALL_COMBAT_BUCKETS
from paper_coev.protocol import digest
from paper_coev.vec_env import classify_opening_regime, extract_public_step_info

from .ledger_env import HANDOVERS, RALLY_MODES, handover, rally_goal, regroup_task

LAYOUTS = ("compact", "spread")
CONTEXTS = tuple((layout, b) for layout in LAYOUTS for b in ALL_COMBAT_BUCKETS)
GENERAL, SPECIALIST = "combat_general", "combat_specialist"
SUCCESSORS = (GENERAL, SPECIALIST)
OPTIONS = tuple((prefix, model) for prefix in (False, True) for model in SUCCESSORS)


def context(opening):
    return opening["spawn_layout"], combat_bucket_key(opening)


@dataclass(frozen=True)
class Plan:
    # One decision for every observable cell. No missing-key fallback.
    routes: tuple[tuple[bool, str], ...]
    max_distance: float = 99.0

    def __post_init__(self):
        if (
            len(self.routes) != len(CONTEXTS)
            or any(x not in OPTIONS or type(x[0]) is not bool for x in self.routes)
            or self.max_distance not in (12.0, 99.0)
        ):
            raise ValueError("invalid opening plan")

    def route(self, op):
        return self.routes[CONTEXTS.index(context(op))]

    @property
    def key(self):
        return digest(asdict(self))


def fixed_plan(gate, model):
    if gate not in ("off", "spread", "all"):
        raise ValueError("unknown opening gate")
    return Plan(tuple((gate == "all" or gate == layout, model) for layout, _ in CONTEXTS))


def resolve_roles(assignments, size=5):
    """P2 extension point. Masks must be a disjoint cover, never last-writer-wins."""
    owners = [None] * size
    for name, mask in assignments.items():
        if not name or len(mask) != size:
            raise ValueError("invalid role assignment")
        for i, active in enumerate(mask):
            if type(active) is not bool or (active and owners[i] is not None):
                raise ValueError("invalid or conflicting role mask")
            if active:
                owners[i] = name
    if None in owners:
        raise ValueError("missing role")
    return owners


class CoordinatorV5:
    """One team option at a time. Never infer a substitute for a missing weight."""

    race = "protoss"

    def __init__(
        self,
        models,
        weights,
        plan,
        n_envs,
        device,
        *,
        gru="reset",
        rally_mode="clipped_west",
        gate_mode=None,
    ):
        if gru not in HANDOVERS or rally_mode not in RALLY_MODES:
            raise ValueError("invalid execution semantics")
        self.gru, self.rally_mode = gru, rally_mode
        self.gate_mode = gate_mode or rally_mode
        if self.gate_mode not in RALLY_MODES:
            raise ValueError("unknown eligibility geometry")
        self.models, self.weights, self.plan = models, weights, plan
        self.device = device
        self.plan_id = plan.key
        self.active = [None] * n_envs
        self.hidden = {}
        for sid in ("regroup", *SUCCESSORS):
            if sid not in models or not weights.get(sid):
                raise ValueError(f"missing checkpoint: {sid}")
            model = models[sid].eval()
            self.hidden[sid] = torch.zeros(1, n_envs, 5, model.hidden_dim, device=device)
        self.last = torch.zeros(n_envs, 5, 11, device=device)
        self.ids = torch.eye(5, device=device)

    def reset_envs(self, env_indices, obs_batch, avail_batch):
        if obs_batch.shape[1] != 5 or avail_batch.shape[1:] != (5, 11):
            raise ValueError("this protocol is restricted to 5v5")
        for w, o, a in zip(env_indices, obs_batch, avail_batch, strict=True):
            for h in self.hidden.values():
                h[:, w].zero_()
            self.last[w].zero_()
            op = classify_opening_regime(extract_public_step_info(o, a, self.race))
            permit, successor = self.plan.route(op)
            xy, vit, alive = extract_ally_xy_vit(o, self.race)
            if not alive.all():
                raise ValueError("invalid opening")
            goal = rally_goal(xy, self.rally_mode)
            distance = float(np.linalg.norm(xy - goal, axis=1).max())
            gate = float(np.linalg.norm(xy - rally_goal(xy, self.gate_mode), axis=1).max())
            eligible = 7.0 <= gate <= self.plan.max_distance
            start = permit and eligible and distance > 3.5
            task = regroup_task(o, self.rally_mode, race=self.race) if start else None
            self.active[w] = {
                "task": task,
                "initial_hp": float(vit.mean()),
                "closed": False,
                "actions": hashlib.sha256(),
                "prefix": hashlib.sha256(),
                "trace": dict(
                    plan_id=self.plan_id,
                    opening_regime=op,
                    gru=self.gru,
                    rally_mode=self.rally_mode,
                    gate_mode=self.gate_mode,
                    goal=goal.tolist(),
                    init_max_dist=distance,
                    gate_distance=gate,
                    permitted=permit,
                    eligible=eligible,
                    already_ready=distance <= 3.5,
                    routed_combat_skill=successor,
                    skill_beats={},
                    segments=[],
                    step_count=0,
                    handovers=[],
                    option_result=None,
                ),
            }

    def _observe_option(self, w, obs, avail, terminal):
        row = self.active[w]
        task, t = row["task"], row["trace"]
        if task is None or t["step_count"] == 0:
            return
        _, done, rec = task.advance(obs, native_done=terminal)
        if (
            not done
            and rec["max_distance"] <= 5.0
            and extract_public_step_info(obs, avail, self.race)["shootable_ally_frac"] >= 0.4
        ):
            done = True
            rec["reason"] = "early_contact_handover"
        if not done:
            return
        if rec["skill_steps"] != t["step_count"]:
            raise RuntimeError("option step misalignment")
        t["option_result"] = dict(
            steps=rec["skill_steps"],
            success=bool(rec["skill_success"]),
            reason=rec["reason"],
            hp_loss=max(0.0, row["initial_hp"] - rec["health"]),
            ended_battle=terminal,
        )
        row["task"] = None
        if not terminal:
            successor = t["routed_combat_skill"]
            h, last = handover(self.hidden[successor][:, w], self.last[w], self.gru)
            t["handovers"].append(
                dict(
                    step=t["step_count"],
                    reason=rec["reason"],
                    successor=successor,
                    hidden_norm=float(h.norm()),
                    last_action_norm=float(last.norm()),
                )
            )

    def _forward(self, sid, w, obs, avail):
        h = self.hidden[sid][:, w]
        x = torch.as_tensor(obs, dtype=torch.float32, device=self.device)
        acts, _, _, updated, _ = self.models[sid].act_step(
            x, avail, self.last[w], self.ids, h, deterministic=True
        )
        h.copy_(updated)
        return acts

    @torch.no_grad()
    def act(self, obs_batch, avail_batch, env_indices, deterministic=True):
        if not deterministic:
            raise ValueError("evaluation must be deterministic")
        actions = []
        for w, o, a in zip(env_indices, obs_batch, avail_batch, strict=True):
            row = self.active[w]
            if row is None or row["closed"]:
                raise RuntimeError("action outside episode")
            self._observe_option(w, o, a, terminal=False)
            t, task = row["trace"], row["task"]
            successor = t["routed_combat_skill"]
            av = torch.as_tensor(a, dtype=torch.float32, device=self.device)
            if task is not None:
                sid = "regroup"
                act = self._forward(sid, w, task.observe(o), av)
                if self.gru == "shadow":
                    self._forward(successor, w, o, av)
            else:
                sid = successor
                act = self._forward(sid, w, o, av)
            aa = act.cpu().numpy()
            if (
                aa.shape != (5,)
                or np.any(aa < 0)
                or np.any(aa >= 11)
                or not np.all(a[np.arange(5), aa] == 1)
            ):
                raise RuntimeError("illegal action")
            self.last[w].copy_(one_hot(act, num_classes=11))
            actions.append(aa)
            if sid not in t["skill_beats"]:
                roles = resolve_roles({sid: [True] * 5})
                t["segments"].append(
                    dict(
                        start=t["step_count"],
                        skill=sid,
                        checkpoint_sha256=self.weights[sid],
                        owners=roles,
                    )
                )
            t["skill_beats"][sid] = t["skill_beats"].get(sid, 0) + 1
            t["step_count"] += 1
            raw = aa.astype("uint8").tobytes()
            row["actions"].update(raw)
            if task is not None:
                row["prefix"].update(raw)
        return np.stack(actions)

    def on_terminal(self, w, obs, avail):
        row = self.active[w]
        if row["closed"]:
            raise RuntimeError("duplicate terminal")
        self._observe_option(w, obs, avail, terminal=True)
        row["closed"] = True

    def get_env_telemetry(self, w):
        row = self.active[w]
        t = row["trace"]
        if not row["closed"] or row["task"] is not None:
            raise RuntimeError("terminal observation was not delivered by the ledger channel")
        return dict(t, actions_sha256=row["actions"].hexdigest(), prefix_sha256=row["prefix"].hexdigest())
