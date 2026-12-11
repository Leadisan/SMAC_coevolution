"""Allow a ready Zealot to strike a reachable enemy while its selected target is out of reach."""
import importlib.util
from pathlib import Path


PREVIOUS = Path(__file__).resolve().parents[1] / "team_tactics_20261119"


def previous_module(stem):
    spec = importlib.util.spec_from_file_location(f"melee_contact_{stem}", PREVIOUS / f"{stem}.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


split = previous_module("split_muster")
combat = previous_module("policy")


def select_contact(state, orders):
    """Return at most one substitution. Compare only current public positions, commands and masks."""
    allies = state["allies"]
    enemies = state["visible_enemies"]
    reserved = dict.fromkeys(enemies, 0.0)
    commands = {}
    for actor, unit in allies.items():
        action = orders[int(actor[1:])]
        if not unit["alive"] or action < 6:
            continue
        enemy = f"e{action - 6}"
        if enemy not in enemies:
            continue
        relation = state["relations"][actor][enemy]
        if not relation["smac_attack_available"]:
            continue
        commands[actor] = enemy
        if relation["in_weapon_range"] is True and unit["weapon_cooldown_loops"] <= state["step_mul"]:
            reserved[enemy] += combat.attack_budget(state, actor, enemy)

    options = []
    for actor, original in commands.items():
        unit = allies[actor]
        if unit["unit_type_id"] != 73 or unit["weapon_cooldown_loops"] > 0:
            continue
        relation = state["relations"][actor][original]
        if relation["in_weapon_range"] is not False or relation["native_weapon_range"] is None:
            continue
        # A small positive gap can disappear during the same control window.
        gap = (relation["distance"] - relation["native_weapon_range"]
               - unit["radius"] - enemies[original]["radius"])
        if gap < .25 or enemies[original]["effective_health"] <= combat.attack_budget(state, actor, original):
            continue
        for enemy, target in enemies.items():
            other = state["relations"][actor][enemy]
            if not other["smac_attack_available"] or other["in_weapon_range"] is not True:
                continue
            remaining = target["effective_health"] - reserved[enemy]
            if remaining <= 0:
                continue
            # Prefer an immediately finishable exposed unit, then the largest
            # inaccessible gap, then an existing local focus that still needs damage.
            finish = remaining <= combat.attack_budget(state, actor, enemy)
            priority = (not finish, -gap, remaining, other["distance"], actor, enemy)
            event = dict(actor=actor, original=original, nearby=enemy,
                         old_distance=relation["distance"], new_distance=other["distance"],
                         gap=round(gap, 3), remaining=round(remaining, 2))
            options.append((priority, event))
    return min(options, key=lambda item: item[0])[1] if options else None


class TeamPolicy:
    def __init__(self, variant):
        if variant != "melee_contact":
            raise ValueError(variant)
        self.controller = split.TeamPolicy("split_muster")
        self.telemetry = {}

    def act(self, payload, base_actions):
        orders = self.controller.act(payload, base_actions)
        branch = self.controller.telemetry["controller"]
        self.telemetry = dict(controller=branch, contact=None)
        if branch == "muster_contact" and self.controller.controller.muster.phase == "muster":
            return orders
        change = select_contact(payload["state"], orders)
        if change:
            orders[int(change["actor"][1:])] = 6 + int(change["nearby"][1:])
            self.telemetry["contact"] = change
        return orders
