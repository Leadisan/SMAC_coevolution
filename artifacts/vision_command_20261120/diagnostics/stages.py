"""Diagnostic switches on the two stages of the frozen R2 controller."""
import importlib.util
from pathlib import Path

source = Path(__file__).resolve().parent.parent / "screen_refined.py"
spec = importlib.util.spec_from_file_location("screen_frozen_refined", source)
refined = importlib.util.module_from_spec(spec)
spec.loader.exec_module(refined)


class TeamPolicy(refined.TeamPolicy):
    def __init__(self, variant):
        if variant not in ("scout_only", "combat_only"):
            raise ValueError(variant)
        super().__init__("screen_refined")
        self.variant = variant

    def scout(self, state, live, actions):
        if self.variant == "combat_only":
            self.record("baseline", "search_stage_disabled")
            return
        super().scout(state, live, actions)

    def act(self, payload, base_actions):
        state = payload["state"]
        if self.variant == "scout_only" and state["visible_enemies"]:
            # Advance the incumbent exactly once. No suppressed withdrawal is
            # executed or entered into the upper controller's return memory.
            self.age += 1
            orders = self.incumbent.act(payload, base_actions)
            live = {a:u for a,u in state["allies"].items() if u["alive"]}
            self.bind(state, live)
            self.telemetry = dict(controller=self.incumbent.telemetry["controller"],
                                  base_orders=orders.copy(), scout=self.front, owner=self.front,
                                  cover=[self.rear] if self.rear else [], visible_evidence={})
            self.record("baseline", "contact_stage_disabled")
            return orders
        return super().act(payload, base_actions)
