"""One-step follow-up for a ranged unit stopped behind the frozen Protoss advance."""
import importlib.util
import math
from pathlib import Path


source = Path(__file__).with_name("advance.py")
spec = importlib.util.spec_from_file_location("frozen_protoss_advance", source)
advance = importlib.util.module_from_spec(spec)
spec.loader.exec_module(advance)
screen = advance.screen


def threat_radii(state, actor):
    """Reproduce the adapter's weapon/target compatibility using public profiles."""
    unit = state["allies"][actor]
    compatible = {"any", "air" if unit["is_flying"] else "ground"}
    if unit["unit_type_id"] == 4:  # Colossi can also be hit by anti-air weapons.
        compatible.add("air")
    radii = {}
    for enemy, foe in state["visible_enemies"].items():
        relation = state["relations"][actor][enemy]
        if relation["enemy_weapon_range_status"] == "no_compatible_weapon":
            continue
        weapons = state["unit_type_profiles"].get(str(foe["unit_type_id"]), {}).get("weapons", [])
        ranges = [w["range"] for w in weapons if w["target_type"] in compatible]
        if not ranges or None in ranges or relation["in_enemy_weapon_range"] is None:
            return None  # Can't certify that a movement enters no new weapon envelope.
        radii[enemy] = (foe["position"], max(ranges) + foe["radius"] + unit["radius"])
    return radii


def safe_follow(state, actor, target, fronts):
    radii = threat_radii(state, actor)
    if radii is None:
        return None
    existing = set(screen.incoming(state, actor))
    point = state["visible_enemies"][target]["position"]
    start = math.dist(screen.position(state, actor), point)
    front_distances = [math.dist(screen.position(state, a), point) for a in fronts]
    # Preserve order relative to every Zealot already ahead, where possible.
    nearest_front_to_cross = max((d for d in front_distances if d < start), default=0)
    options = []
    for action, endpoint in screen.destinations(state, actor):
        distance = math.dist(endpoint, point)
        if distance >= start - 1e-9:
            continue
        predicted = {e for e, (pos, radius) in radii.items()
                     if math.dist(endpoint, pos) <= radius}
        if predicted <= existing:
            options.append((distance < nearest_front_to_cross, distance, action,
                            endpoint, sorted(predicted)))
    if not options:
        return None
    crossed, _, action, endpoint, predicted = min(options)
    return action, dict(previous_action=1, previous_intent="hold_blocked",
                        endpoint=endpoint, previous_threats=sorted(existing),
                        predicted_threats=predicted, crossed_front=crossed)


class TeamPolicy(advance.TeamPolicy):
    def __init__(self, variant):
        if variant != "follow_step":
            raise ValueError(variant)
        super().__init__("advance")

    def act(self, payload, base_actions):
        orders = super().act(payload, base_actions)
        self.telemetry["advance_orders"] = orders.copy()
        if self.telemetry["phase"] not in ("press", "cover_fire"):
            return orders
        state = payload["state"]
        evidence = self.telemetry["visible_evidence"]
        for actor in evidence["ranged"]:
            detail = evidence["unit_orders"][actor]
            target = detail["target"]
            if detail["intent"] != "hold_blocked" or target not in state["visible_enemies"]:
                continue
            # The frozen parent marks hold_blocked only after checking all
            # visible enemies for an available, physically in-range shot.
            picked = safe_follow(state, actor, target, evidence["frontline"])
            if picked is not None:
                action, record = picked
                orders[screen.index(actor)] = action
                detail.update(intent="follow_step", action=action, follow_step=record)
        return orders
