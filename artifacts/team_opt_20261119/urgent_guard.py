"""Apply the front-line rescue only while recent losses and current reach both support it."""
import importlib.util
from pathlib import Path


source = Path(__file__).with_name("front_guard.py")
spec = importlib.util.spec_from_file_location("urgent_guard_front", source)
front = importlib.util.module_from_spec(spec)
spec.loader.exec_module(front)
from current.skills.focus_fire import _compatible_weapon


def ongoing_threat(state, owner, history):
    unit = state["allies"][owner]
    previous, middle, current = history
    threshold = 0.06 * (unit["max_health"] + unit["max_shield"])
    if min(previous - middle, middle - current) < threshold or middle - current <= 0.5:
        return False
    relations = state["relations"][owner]
    enemies = state["visible_enemies"]
    closest = min(enemies, key=lambda key: (relations[key]["distance"], key))
    distance = relations[closest]["distance"]
    if distance > 6.0:
        return False
    if relations[closest]["in_enemy_weapon_range"] is True:
        return True
    enemy = enemies[closest]
    profile = state["unit_type_profiles"].get(str(enemy["unit_type_id"]), {})
    weapon = _compatible_weapon(profile, unit)
    if not weapon or weapon.get("range") is None:
        return False
    reach = weapon["range"] + unit["radius"] + enemy["radius"]
    return distance <= reach + 1.0


class TeamPolicy:
    def __init__(self, variant):
        if variant != "urgent_guard":
            raise ValueError(variant)
        self.front = front.TeamPolicy("front_guard")
        self.telemetry = {}

    def act(self, payload, base_actions):
        orders = self.front.act(payload, base_actions)
        self.telemetry = dict(self.front.telemetry)
        if self.telemetry["event"] != "rejoin_support":
            return orders
        owner = self.telemetry["owner"]
        if not ongoing_threat(payload["state"], owner, self.front.history[owner]):
            orders[int(owner[1:])] = self.telemetry["old"]
            self.front.spent = False
            self.telemetry.update(event=None, deferred_owner=owner)
        return orders
