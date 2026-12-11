"""Stateful, parameterized upper plan for Protoss 5v5. One instance per game."""
from dataclasses import dataclass, fields
from importlib.util import module_from_spec, spec_from_file_location
from itertools import combinations
import json
import math
from pathlib import Path
from statistics import median


DIRECTORY = Path(__file__).resolve().parent
COMBAT_SOURCE = DIRECTORY.parents[2] / "artifacts/team_tactics_20261119/policy.py"
spec = spec_from_file_location("frozen_split_muster_combat", COMBAT_SOURCE)
combat_policy = module_from_spec(spec)
spec.loader.exec_module(combat_policy)


@dataclass(frozen=True)
class Parameters:
    compact_diameter: float
    gather_radius: float
    required_gathered: int
    max_straggler_distance: float
    min_attackers: int
    ready_wait_steps: int
    max_muster_steps: int
    min_alive_to_muster: int
    at_slot_radius: float

    @classmethod
    def load(cls, overrides=None):
        values = json.loads((DIRECTORY / "parameters.json").read_text())
        if isinstance(overrides, (str, Path)):
            overrides = json.loads(Path(overrides).read_text())
        if overrides is not None:
            if not isinstance(overrides, dict):
                raise ValueError("Parameters must be an object or a JSON object file")
            values.update(overrides)
        result = cls(**values)
        for field in fields(result):
            value = getattr(result, field.name)
            if field.type is int:
                if type(value) is not int or value < 1:
                    raise ValueError(f"{field.name} requires a positive integer")
            elif type(value) not in (int, float) or not math.isfinite(value) or value < 0:
                raise ValueError(f"{field.name} requires a finite nonnegative distance")
        if max(result.required_gathered, result.min_attackers, result.min_alive_to_muster) > 5:
            raise ValueError("Unit counts cannot exceed five in this plan")
        return result


class TeamPolicy:
    def __init__(self, variant="split_muster_tree", parameters=None):
        if variant != "split_muster_tree":
            raise ValueError(variant)
        self.params = Parameters.load(parameters)
        self.phase = "start"
        self.age = 0
        self.ready_age = 0
        self.anchor = None
        self.slots = {}
        self.combat = None
        self.telemetry = {}

    def _start(self, state, live):
        positions = [unit["position"] for unit in live.values()]
        diameter = max((math.dist(a, b) for a, b in combinations(positions, 2)), default=0.)
        compact = diameter <= self.params.compact_diameter
        self.telemetry = {"initial_allied_diameter": diameter,
                          "controller": "kite" if compact else "muster_contact"}
        self.combat = combat_policy.TeamPolicy("kite" if compact else "contact")
        if compact:
            self.phase = "combat"
            return

        # The original opener also tests a hard-coded diameter here. Construct
        # its rally_volley slots directly so changing the upper threshold works.
        xs, ys = zip(*positions)
        center_x = (state.get("search_location") or (16., 16.))[0]
        forward = 1 if center_x >= median(xs) else -1
        rear_x = sorted(xs, reverse=forward < 0)[1]
        x = max(2., min(30., rear_x))
        y = max(2.5, min(29.5, median(ys)))
        self.anchor = (x, y)
        for melee in (True, False):
            row = [a for a, u in live.items() if u["type"].lower().startswith("zealot") == melee]
            row.sort(key=lambda a: live[a]["position"][1])
            for i, actor in enumerate(row):
                self.slots[actor] = (x + forward * (1.15 if melee else -.8),
                                     y + (i - (len(row) - 1) / 2) * 1.35)
        self.phase = "muster"

    def _muster_orders(self, state, live, distances, attackable, base_actions):
        orders = list(base_actions)
        for actor, unit in live.items():
            index = int(actor[1:])
            if distances[actor] <= self.params.at_slot_radius:
                choices = attackable[actor]
                if choices and unit["weapon_cooldown_loops"] <= state["step_mul"]:
                    if orders[index] not in [6 + int(e[1:]) for e in choices]:
                        target = min(choices, key=lambda e: (
                            state["visible_enemies"][e]["effective_health"],
                            state["relations"][actor][e]["distance"]))
                        orders[index] = 6 + int(target[1:])
                else:
                    orders[index] = 1
                continue
            options = [(distances[actor], 1)]
            for action in state["movement_candidates"][actor]:
                action = int(action)
                point = combat_policy.predicted_move(state, actor, action)["destination"]
                options.append((math.dist(point, self.slots[actor]), action))
            orders[index] = min(options)[1]
        return orders

    def act(self, payload, base_actions):
        state = payload["state"]
        live = {k: u for k, u in state["allies"].items() if u["alive"]}
        if self.phase == "start":
            self._start(state, live)

        if self.phase == "muster":
            self.age += 1
            distances = {a: math.dist(u["position"], self.slots[a]) for a, u in live.items()}
            gathered = sum(d <= self.params.gather_radius for d in distances.values())
            ready = (gathered >= min(self.params.required_gathered, len(live)) and
                     max(distances.values(), default=0) <= self.params.max_straggler_distance)
            self.ready_age = self.ready_age + 1 if ready else 0
            attackable = {
                a: [e for e, rel in state["relations"][a].items() if rel["smac_attack_available"]]
                for a in live
            }
            n_attackers = sum(bool(choices) for choices in attackable.values())
            release = ready and (n_attackers >= self.params.min_attackers or
                                 self.ready_age >= self.params.ready_wait_steps)
            if release or self.age > self.params.max_muster_steps or len(live) < self.params.min_alive_to_muster:
                self.phase = "combat"
            else:
                self.telemetry.update(phase=self.phase, leaf="rally_volley")
                return self._muster_orders(state, live, distances, attackable, base_actions)

        # The combat leaf owns target memory. Calling it even with no visible
        # enemy both clears stale focus and returns the original search orders.
        leaf = self.combat.variant if state["visible_enemies"] else "base_search"
        self.telemetry.update(phase=self.phase, leaf=leaf)
        return self.combat.act(payload, base_actions)
