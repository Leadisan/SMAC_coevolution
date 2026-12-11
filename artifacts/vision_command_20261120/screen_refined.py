"""GLM's second public-state contact/withdrawal policy; keep the first scout."""
import importlib.util
import math
from pathlib import Path

source = Path(__file__).with_name("screen_command.py")
spec = importlib.util.spec_from_file_location("vision_command_round1", source)
r1 = importlib.util.module_from_spec(spec)
spec.loader.exec_module(r1)


def recent_damage(unit):
    return unit["health_lost_since_previous_decision"] + unit["shield_lost_since_previous_decision"]


def projected_threats(state, front, orders):
    unit = state["allies"][front]
    # Cardinal moves have a public, bounded one-step prediction. Keep the current
    # position for attack/stop: native pursuit direction is not observable yet.
    pos = dict(r1.destinations(state, front)).get(orders[r1.index(front)], unit["position"])
    threats = []
    for key, enemy in state["visible_enemies"].items():
        profile = state["unit_type_profiles"].get(str(enemy["unit_type_id"]), {})
        ranges = [w["range"] for w in profile.get("weapons", [])
                  if w["target_type"] in ("ground", "any") and w["range"] is not None]
        if ranges and math.dist(pos, enemy["position"]) <= max(ranges) + unit["radius"] + enemy["radius"]:
            threats.append(key)
    return threats


def potential_finish(state):
    targets = [e for e, unit in state["visible_enemies"].items() if unit["effective_health"] <= 30]
    return any(unit["alive"] and unit["weapon_cooldown_loops"] <= state["step_mul"]
               and any(r1.legal_shot(state, a, e) for e in targets)
               for a, unit in state["allies"].items())


class TeamPolicy(r1.TeamPolicy):
    def __init__(self, variant):
        if variant != "screen_refined":
            raise ValueError(variant)
        super().__init__("screen_command")

    def withdraw(self, state, actions, threats):
        front, rear = self.front, self.rear
        unit = state["allies"][front]
        loss = recent_damage(unit)
        ev = self.telemetry["visible_evidence"]
        ev["recent_front_loss"] = loss
        if len(threats) < 2 or (unit["effective_health"] > 100 and loss <= 0):
            return "pressure_without_damage"
        if potential_finish(state):
            return "team_finishing_window"
        can_cover = [e for e in threats if r1.legal_shot(state,rear,e)]
        if state["allies"][rear]["weapon_cooldown_loops"] > 2 or not can_cover:
            return "cover_cannot_fire"
        target = min(can_cover, key=lambda e: (e != r1.attack_target(actions,rear),
                     state["visible_enemies"][e]["effective_health"], e))
        enemy_pos = state["visible_enemies"][target]["position"]
        fpos,rpos = r1.position(state,front),r1.position(state,rear)
        start = math.dist(fpos,enemy_pos)
        reach = 6 if state["allies"][rear]["unit_type_id"]==74 else 7
        routes = [(math.dist(pos,enemy_pos)-start,-math.dist(pos,rpos),
                   action==actions[r1.index(front)],-action)
                  for action,pos in r1.destinations(state,front)
                  if math.dist(pos,enemy_pos)>start+.01 and math.dist(pos,rpos)<=reach+1]
        if not routes:
            return "no_improving_route"
        gain,_,_,neg_action = max(routes)
        ev["bound_threat_distance_gain"] = round(gain,3)
        ev["nearest_threat_distance_gain"] = round(
            min(math.dist(dict(r1.destinations(state,front))[-neg_action],state["visible_enemies"][e]["position"]) for e in threats)
            -min(math.dist(fpos,state["visible_enemies"][e]["position"]) for e in threats),3)
        actions[r1.index(front)] = -neg_action
        actions[r1.index(rear)] = r1.attack(target)
        self.retreat_at = self.age
        self.low_pressure = 0
        self.record("withdraw","cover_ready_and_route",target)
        return "executed"

    def act(self, payload, base_actions):
        state = payload["state"]
        old_phase = self.phase
        if self.front and state["allies"][self.front]["alive"] and recent_damage(state["allies"][self.front])>0:
            self.retreat_at = None
            self.low_pressure = 0
        orders = super().act(payload,base_actions)
        trace = self.telemetry
        if trace["phase"] in ("scout","counter","withdraw") or trace["trigger"] in ("muster_in_progress","no_mixed_pair"):
            return orders
        base = trace["base_orders"]
        unit = state["allies"][self.front]
        projected = projected_threats(state,self.front,base)
        trace["visible_evidence"].update(projected_front_threats=projected,recent_front_loss=recent_damage(unit))
        if trace["phase"]=="screen" and (unit["effective_health"]>=120 or not projected):
            trace["phase"],trace["trigger"],trace["target"] = "baseline","preserve_combat",None
            trace["transition"] = {"from":old_phase,"to":"baseline"}
            self.phase = "baseline"
            return base.copy()
        # R1 alignment is eligible only where the incumbent R1 did not hand
        # control back (no legal route or unavailable partner still hand back).
        return orders
