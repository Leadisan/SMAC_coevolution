"""Frozen upper gate and lower role edit for native SMACv2 Protoss 5v5."""
from pathlib import Path
import sys
from types import FunctionType

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
sys.path[:0] = [str(ROOT), str(ROOT / "smacv2")]
from hierarchical_coevolution.study import skill_runtime, PlanManager
from hierarchical_coevolution.runtime import CHOICES, choose, observable_features
from bridge.config import digest

BASE = skill_runtime.load_manager("current")
COVER = skill_runtime._load_module("skills.cover_retreat")
ARMS = ("P0_K0", "Pgate_K0", "P0_K1", "Pgate_K1")


def lowest_ally(state):
    return min((a for a, u in state["allies"].items() if u["alive"]),
               key=lambda a: (COVER.survival_ratio(state["allies"][a]), int(a[1:])),
               default=None)


def inspect_primary(state, result):
    primary = lowest_ally(state)
    movement = result["retreat_actions"].get(primary, {})
    accepted = movement.get("selected_action") in (2, 3, 4, 5)
    # Both counts compare positions under the same currently visible opponents.
    # Score mixes position, pressure, fire opportunity and support. Recording
    # these separately avoids interpreting a positive score as observed safety.
    less_exposure = (accepted and movement["selected_threat_count"] <
                     movement["standing_threat_count"])
    improvement = movement.get("improvement")
    return {"primary": primary, "primary_move_accepted": accepted,
            "primary_move_improves": bool(accepted and (less_exposure or
                                                 (improvement is not None and improvement > 0))),
            "predicted_exposure_reduced": bool(less_exposure),
            "score_improvement": improvement,
            "preview_reason": movement.get("reason", "primary_not_in_retreat_role"),
            "preview_action": movement.get("selected_action"),
            "k0_retreat_units": result["retreat_units"]}


def bind_global(function, **overrides):
    """Bind a new function namespace; leave the upstream module untouched."""
    return FunctionType(function.__code__, {**function.__globals__, **overrides},
                        function.__name__, function.__defaults__, function.__closure__)


def restricted_allocator(state, n_agents, **kwargs):
    original = COVER.allocate_cover_retreat(state, n_agents, **kwargs)
    preview = inspect_primary(state, original)
    primary = preview["primary"]
    if (preview["primary_move_accepted"] or primary not in original["retreat_units"]
            or len(original["retreat_units"]) < 2):
        return original

    def primary_only(state, candidates):
        return COVER.assign_cover_roles(state, {primary: candidates[primary]})

    # Reallocate the entire cover fire budget using the normal allocator.
    # Entry danger and hysteresis thresholds still see the original observations.
    allocate = bind_global(COVER.allocate_cover_retreat, assign_cover_roles=primary_only)
    return allocate(state, n_agents, **kwargs)


class RestrictedManager(BASE):
    _step_cover_retreat = bind_global(BASE._step_cover_retreat,
                                     allocate_cover_retreat=restricted_allocator)


class MechanismManager(PlanManager):
    def __init__(self, *, arm, plan, plan_sha256, **kwargs):
        if arm not in ARMS or kwargs.get("unit_value_params", {}).get("mode", "off") != "off":
            raise ValueError("Unsupported study condition")
        base = RestrictedManager if arm.endswith("_K1") else BASE
        super().__init__(base, arm=arm, plan=plan, plan_sha256=plan_sha256, **kwargs)

    def step(self, payload, n_agents):
        boundary = self.pending
        manager = self.manager
        features = observable_features(payload, n_agents)
        memory = digest({k: v for k, v in vars(manager).items() if k != "stats"})
        requested, rule = choose(self.plan, features) if boundary else (self.choice, self.rule_index)
        cover = requested == "cover_retreat"
        mechanism = {"requested_choice": requested, "primary": None, "preview_reason": None,
                     "primary_move_improves": None, "gate_blocked": False,
                     "reassigned_supporters": [], "base_memory_before_select_sha256": memory}
        if cover:
            # At a boundary, native select(cover) clears assignments and retreat
            # roles while preserving per-unit previous movements. No SC2 lookahead.
            allocation = COVER.allocate_cover_retreat(
                payload["state"], n_agents, parameters={**manager.cover_params, **manager.combat_params},
                previous_assignments=None if boundary else manager.target_assignments,
                retreating_units=[] if boundary else manager.retreat_units,
                move_history=manager._last_move, unit_values=None)
            mechanism.update(inspect_primary(payload["state"], allocation))
        if boundary:
            gate_blocked = self.arm.startswith("Pgate_") and cover and not mechanism["primary_move_improves"]
            mechanism["gate_blocked"] = gate_blocked
            self.choice = "adaptive_balanced" if gate_blocked else requested
            self.rule_index = rule
            skill, posture = CHOICES[self.choice]
            manager.select(skill, posture=posture)
        self.pending = False
        actions, telemetry = manager.step(payload, n_agents)
        if telemetry["skill"] == "cover_retreat":
            mechanism["reassigned_supporters"] = sorted(set(mechanism["k0_retreat_units"]) -
                                                        set(telemetry["retreat_units"]))
        if len(actions) != n_agents:
            raise ValueError("Number of actions differs from team size")
        for i, action in enumerate(actions):
            criteria = payload["questions"].get(f"u{i}", {}).get("criteria")
            if not (str(action) in criteria if criteria else action == 0):
                raise ValueError(f"Illegal action for u{i}: {action}")
        telemetry["coevolution"] = {
            "arm": self.arm, "decision_boundary": boundary, "choice": self.choice,
            "selected_skill": manager.current_skill, "posture": manager.posture, "features": features,
            "rule_index": self.rule_index, "plan_sha256": self.plan_sha256,
            "online_llm_calls": 0, "executor_trained": False,
        }
        telemetry["mechanism"] = mechanism
        return actions, telemetry
