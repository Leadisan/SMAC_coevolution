"""Team-level micro for the three Protoss units, with target-scoring weights read from opening_config.

Copy of team_tactics_20261119/policy.py. With no weights set every expression has the frozen value."""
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
    target = min(enemies, key=lambda e: turns_to_contact(e) - (WEIGHTS()['approach_focus'] if e == focus else 0))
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
    import opening_config
    knobs = dict(k_cd=3., k_z=3.7, k_zw=2.0, k_r=6.6, k_rw=.22, k_cost=.28, k_slack=.15)
    knobs.update({k: float(v) for k, v in (opening_config.CONFIG.get('p') or {}).items() if k in knobs})
    if species(unit) == "zealot" or unit["weapon_cooldown_loops"] <= state["step_mul"] + knobs['k_cd']:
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
                result += knobs['k_zw'] * max(0.0, knobs['k_z'] - distance)
            else:
                relation = state["relations"][actor][e]
                if relation["in_enemy_weapon_range"]:
                    result += knobs['k_rw'] * max(0.0, knobs['k_r'] - distance)
        return result
    best = pressure(origin)
    selected = None
    for action in state["movement_candidates"][actor]:
        point = predicted_move(state, actor, action)["destination"]
        if math.dist(point, target_pos) > reach - knobs['k_slack']:
            continue
        cost = pressure(point) + knobs['k_cost']
        if cost < best:
            best, selected = cost, int(action)
    return selected


DEFAULT_WEIGHTS = dict(gap=.8, illegal=.65, unready=.77, val_colossus=1.8, val_stalker=1.12, prior=1.12,
                        splash=.65, zealot_distance=.35, overkill=1., approach_focus=1.6)


def WEIGHTS():
    import opening_config
    chosen = opening_config.CONFIG.get('p') or {}
    weights = dict(DEFAULT_WEIGHTS)
    for key in DEFAULT_WEIGHTS:
        if key in chosen:
            weights[key] = float(chosen[key])
    return weights


class TeamPolicy:
    def __init__(self, variant):
        if variant not in VARIANTS:
            raise ValueError(variant)
        self.variant = variant
        self.w = WEIGHTS()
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
        w = self.w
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
                access = 1.0 / (1.0 + w['gap']*gap)
                if e not in legal[a]:
                    access *= w['illegal']
                ready = allies[a]["weapon_cooldown_loops"] <= state["step_mul"]
                future_volley += hit[a,e] * access * (1.0 if ready else w['unready'])
            value = {"colossus": w['val_colossus'], "stalker": w['val_stalker']}.get(species(enemy), 1.0)
            prior = w['prior'] if enemy["tag"] == self.last_focus else 1.0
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
            preferred = [e for e in choices if allocated[e] < w['overkill']*enemies[e]["effective_health"]]
            def score(e):
                rank = team_score[e]
                if self.variant != "focus" and species(unit) == "colossus":
                    rank *= 1 + w['splash']*splash_neighbors(unit["position"], enemies[e], enemies)
                if self.variant != "focus" and species(unit) == "zealot":
                    rank /= 1 + w['zealot_distance']*state["relations"][a][e]["distance"]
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
