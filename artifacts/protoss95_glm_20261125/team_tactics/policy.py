"""Team-level micro for the three Protoss units in this SMACv2 game."""
import math
import sys
from pathlib import Path

SKILLS = Path(__file__).resolve().parents[2] / "SMAC_skills/skills"
if str(SKILLS) not in sys.path:
    sys.path.insert(0, str(SKILLS))
from current.skills.damage_model import expected_attack_damage_details
from current.skills.movement_scoring import engagement_reach, predicted_move

VARIANTS = ("focus", "contact", "kite")


def species(unit):
    return unit["type"].lower().removesuffix("_rl")


def splash_neighbors(origin, enemy, enemies):
    """Continuous preference for visible neighbors across a Colossus beam."""
    x, y = enemy["position"]
    dx, dy = x - origin[0], y - origin[1]
    length = max(math.hypot(dx, dy), .01)
    total = 0.0
    for other in enemies.values():
        if other["tag"] == enemy["tag"]:
            continue
        a, b = other["position"][0] - x, other["position"][1] - y
        along = abs(dx*a + dy*b) / length
        across = abs(-dy*a + dx*b) / length
        total += max(0, 1 - along / 1.5) * max(0, 1 - across / 2.4)
    return total


def attack_budget(state, actor, enemy):
    estimate = expected_attack_damage_details(state, actor, enemy)["estimate"]
    return estimate if estimate is not None else 12.0


def approach(state, actor, enemies, focus, reserved):
    unit = state["allies"][actor]
    moves = state["movement_candidates"][actor]
    own_melee = species(unit) == "zealot"
    def turns_to_contact(enemy):
        row = state["relations"][actor][enemy]
        return max(0, row["distance"] - (engagement_reach(state, actor, enemy) or 1.0))
    target = min(enemies, key=lambda e: turns_to_contact(e) - (1.6 if e == focus else 0))
    target_xy = enemies[target]["position"]
    candidates = []
    for action in moves:
        point = predicted_move(state, actor, action)["destination"]
        gap = math.dist(point, target_xy)
        crowd = 0.0
        if own_melee:
            for other, dest in reserved.items():
                radius = unit["radius"] + state["allies"][other]["radius"]
                crowd += max(0, radius + .25 - math.dist(point, dest))
        candidates.append((gap + 1.8*crowd, int(action), point))
    if not candidates:
        return 1
    _, action, destination = min(candidates)
    reserved[actor] = destination
    return action


def cooldown_move(state, actor, target):
    """Leave only on cooldown, prefer escaping closing melee inside our own range."""
    unit = state["allies"][actor]
    if species(unit) == "zealot" or unit["weapon_cooldown_loops"] <= state["step_mul"] + 3:
        return None
    target_pos = state["visible_enemies"][target]["position"]
    reach = engagement_reach(state, actor, target)
    if reach is None:
        return None
    origin = unit["position"]
    enemies = state["visible_enemies"]
    def pressure(point):
        result = 0.0
        for e, enemy in enemies.items():
            distance = math.dist(point, enemy["position"])
            if species(enemy) == "zealot":
                result += 2.0 * max(0.0, 3.7 - distance)
            else:
                relation = state["relations"][actor][e]
                if relation["in_enemy_weapon_range"]:
                    result += .22 * max(0.0, 6.6 - distance)
        return result
    best = pressure(origin)
    selected = None
    for action in state["movement_candidates"][actor]:
        point = predicted_move(state, actor, action)["destination"]
        if math.dist(point, target_pos) > reach - .15:
            continue
        cost = pressure(point) + .28
        if cost < best:
            best, selected = cost, int(action)
    return selected


class TeamPolicy:
    def __init__(self, variant):
        if variant not in VARIANTS:
            raise ValueError(variant)
        self.variant = variant
        self.last_focus = None

    def act(self, payload, base_actions):
        state = payload["state"]
        allies = state["allies"]
        enemies = state["visible_enemies"]
        actions = list(map(int, base_actions))
        if not enemies:
            self.last_focus = None
            return actions

        actors = list(payload["questions"])
        legal = {a: [e for e in enemies if state["relations"][a][e]["smac_attack_available"]]
                 for a in actors}
        hit = {(a,e): attack_budget(state,a,e) for a in actors for e in enemies}
        team_score = {}
        for e, enemy in enemies.items():
            future_volley = 0.0
            for a in actors:
                row = state["relations"][a][e]
                gap = max(0., row["distance"] - (engagement_reach(state,a,e) or 1.0))
                # A melee unit needing several moves contributes less than an available shooter.
                access = 1.0 / (1.0 + .8*gap)
                if e not in legal[a]:
                    access *= .65
                ready = allies[a]["weapon_cooldown_loops"] <= state["step_mul"]
                future_volley += hit[a,e] * access * (1.0 if ready else .77)
            value = {"colossus": 1.8, "stalker": 1.12}.get(species(enemy), 1.0)
            prior = 1.12 if enemy["tag"] == self.last_focus else 1.0
            team_score[e] = future_volley * value * prior / max(1,enemy["effective_health"])
        primary = max(enemies, key=team_score.get)
        self.last_focus = enemies[primary]["tag"]
        allocated = dict.fromkeys(enemies, 0.0)
        reserved = {}
        for a in sorted(actors, key=lambda actor: (len(legal[actor]),int(actor[1:]))):
            unit = allies[a]
            i = int(a[1:])
            choices = legal[a]
            if not choices:
                if self.variant != "focus":
                    actions[i] = approach(state, a, enemies, primary, reserved)
                continue
            preferred = [e for e in choices if allocated[e] < enemies[e]["effective_health"]]
            def score(e):
                rank = team_score[e]
                if self.variant != "focus" and species(unit) == "colossus":
                    rank *= 1 + .65*splash_neighbors(unit["position"], enemies[e], enemies)
                if self.variant != "focus" and species(unit) == "zealot":
                    rank /= 1 + .35*state["relations"][a][e]["distance"]
                return rank
            target = max(preferred or choices, key=score)
            attack = 6 + int(target[1:])
            if self.variant == "kite":
                move = cooldown_move(state,a,target)
                if move is not None:
                    actions[i] = move
                    continue
            actions[i] = attack
            row = state["relations"][a][target]
            if unit["weapon_cooldown_loops"] <= state["step_mul"] and row["in_weapon_range"] is True:
                allocated[target] += hit[a,target]
        return actions
