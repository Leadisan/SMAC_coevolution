"""Protoss 5v5: scout with the frozen opening, then press and provide covering fire."""
import importlib.util
import math
from pathlib import Path


SOURCE = Path(__file__).resolve().parent.parent / "vision_command_20261120/screen_command.py"
spec = importlib.util.spec_from_file_location("frozen_protoss_screen", SOURCE)
screen = importlib.util.module_from_spec(spec)
spec.loader.exec_module(screen)


def choose_target(state, actor, candidates, incumbent_target):
    if incumbent_target in candidates:
        return incumbent_target
    return min(candidates, key=lambda enemy: (
        state["visible_enemies"][enemy]["effective_health"],
        state["relations"][actor][enemy]["distance"], enemy))


def approach(state, actor, destination, original_order, front_limit=0):
    """Keep an incumbent approach if legal and improving; otherwise close directly."""
    distance = math.dist(screen.position(state, actor), destination)
    options = []
    for action, endpoint in screen.destinations(state, actor):
        remaining = math.dist(endpoint, destination)
        if remaining < distance - .01 and remaining >= front_limit:
            options.append((action != original_order, remaining, action))
    return min(options)[-1] if options else 1


class TeamPolicy(screen.TeamPolicy):
    def __init__(self, variant):
        if variant not in ("advance", "advance_plain"):
            raise ValueError(variant)
        super().__init__("screen_command")
        self.prioritize_cover = variant == "advance"
        self.engaged = False
        self.last_seen = None

    def act(self, payload, base_actions):
        state = payload["state"]
        orders = self.incumbent.act(payload, base_actions)
        live = {a: u for a, u in state["allies"].items() if u["alive"]}
        fronts = [a for a in live if live[a]["unit_type_id"] == 73]
        ranged = [a for a in live if live[a]["unit_type_id"] in (74, 4)]
        mixed = self.bind(state, live)
        enemies = state["visible_enemies"]
        evidence = dict(frontline=fronts, ranged=ranged, unit_orders={},
                        damaged_fronts=[], threats_by_damaged_front={})
        self.telemetry = dict(controller=self.incumbent.telemetry["controller"],
                              base_orders=orders.copy(), scout=self.front, owner=self.front,
                              cover=[self.rear] if self.rear else [], target=None,
                              visible_evidence=evidence)
        if not self.engaged:
            if not mixed:
                self.record("baseline", "no_mixed_pair")
                return orders
            if not enemies:
                if (self.incumbent.telemetry["controller"] == "muster_contact"
                        and self.incumbent.controller.muster.phase != "combat"):
                    self.record("baseline", "muster_in_progress")
                else:
                    self.scout(state, live, orders)
                return orders
            self.engaged = True

        actors = fronts + ranged
        unit_orders = evidence["unit_orders"]
        if not enemies:
            # Continue to the last public contact, then use the public search point.
            # Once the spot has been reached, forget it for the entire team.
            if self.last_seen is not None and any(
                    math.dist(live[a]["position"], self.last_seen) <= 2 for a in actors):
                self.last_seen = None
            point = self.last_seen if self.last_seen is not None else state["search_location"]
            for actor in actors:
                i = screen.index(actor)
                orders[i] = approach(state, actor, point, orders[i])
                unit_orders[actor] = dict(role="front" if actor in fronts else "ranged",
                                          intent="pursue" if orders[i] != 1 else "hold_blocked",
                                          action=orders[i], target=None)
            evidence["pursuit_point"] = point
            self.record("pursuit", "last_seen" if self.last_seen is not None else "search_location")
            return orders

        anchor = self.front or (actors[0] if actors else None)
        if anchor is None:
            self.record("baseline", "no_live_actor")
            return orders
        nearest = min(enemies, key=lambda e: (state["relations"][anchor][e]["distance"], e))
        self.last_seen = tuple(enemies[nearest]["position"])
        damaged = [a for a in fronts if live[a]["health_lost_since_previous_decision"] > 0
                   or live[a]["shield_lost_since_previous_decision"] > 0]
        threats = {a: screen.incoming(state, a) for a in damaged}
        threat_set = {enemy for targets in threats.values() for enemy in targets}
        evidence.update(damaged_fronts=damaged, threats_by_damaged_front=threats)
        covered = []
        for actor in actors:
            i = screen.index(actor)
            role = "front" if actor in fronts else "ranged"
            base_target = screen.attack_target(orders, actor)
            relations = state["relations"][actor]
            reachable = [e for e in enemies if screen.legal_shot(state, actor, e)]
            protection = [e for e in reachable if e in threat_set] if role == "ranged" else []
            legal = [e for e in enemies if relations[e]["smac_attack_available"]]
            # A melee attack command from just outside native range pursues the
            # target. It is labelled separately so it cannot be credited as a hit.
            normal_choices = reachable or (legal if role == "front" else [])
            ordinary = (choose_target(state, actor, normal_choices, base_target)
                        if normal_choices else None)
            if ordinary is not None:
                target = (choose_target(state, actor, protection, base_target)
                          if self.prioritize_cover and protection else ordinary)
                orders[i] = screen.attack(target)
                if target in protection:
                    intent = "cover_attack"
                    covered.append(target)
                else:
                    intent = "attack" if target in reachable else "attack_pursuit"
            else:
                target = min(enemies, key=lambda e: (relations[e]["distance"], e))
                point = enemies[target]["position"]
                # The leading Zealot sets the advance limit for out-of-range
                # backliners. Already overtaken Zealots catch up while they hold.
                limit = min((math.dist(live[a]["position"], point) for a in fronts),
                            default=0) if role == "ranged" else 0
                orders[i] = approach(state, actor, point, orders[i], limit)
                intent = "advance" if orders[i] != 1 else "hold_blocked"
            unit_orders[actor] = dict(role=role, intent=intent, target=target, action=orders[i],
                                      ordinary_target=ordinary, cover_candidates=protection,
                                      cover_retarget=ordinary is not None and target != ordinary)
        self.record("cover_fire" if covered else "press",
                    "front_hit_cover_available" if covered else "continue_contact",
                    covered[0] if covered else nearest)
        return orders
