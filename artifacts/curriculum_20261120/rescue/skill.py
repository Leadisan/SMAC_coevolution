"""One short SC2 opportunity per game, layered over the frozen split_muster."""
import importlib.util
import math
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
spec = importlib.util.spec_from_file_location("screen_tools", ROOT / "artifacts/vision_command_20261120/screen_command.py")
screen = importlib.util.module_from_spec(spec)
spec.loader.exec_module(screen)
REACH = {73: .1, 74: 6., 4: 7.}


def health(unit):
    return unit["health"] + unit["shield"]


def fraction(unit):
    return health(unit) / (unit["max_health"] + unit["max_shield"])


def recent_loss(unit):
    return unit["health_lost_since_previous_decision"] + unit["shield_lost_since_previous_decision"]


def rescue_candidate(state, orders, mode):
    allies = {i: u for i, u in state["allies"].items() if u["alive"]}
    enemies = state["visible_enemies"]
    for owner, unit in sorted(allies.items(), key=lambda item: (fraction(item[1]), item[0])):
        threats = screen.incoming(state, owner)
        if not threats or fraction(unit) > .42 or recent_loss(unit) <= 0:
            continue
        for foe in sorted(threats, key=lambda e: (health(enemies[e]), e)):
            near = enemies[foe]["position"]
            shooters = [u for u in allies if u != owner and screen.legal_shot(state, u, foe)
                        and allies[u]["weapon_cooldown_loops"] <= 8]
            if not shooters:
                continue
            old = orders.copy()
            if mode == "priority":
                # Only change shooters needed for a plausible kill within two volleys.
                shooters = [u for u in shooters if allies[u]["unit_type_id"] in (4, 74)]
                committed = sum(screen.combat.attack_budget(state,u,foe) for u in allies
                                if u not in shooters and screen.attack_target(old,u)==foe and screen.legal_shot(state,u,foe)
                                and allies[u]["weapon_cooldown_loops"] <= 8)
                for helper in sorted(shooters, key=lambda u: (screen.attack_target(old,u)!=foe, -screen.combat.attack_budget(state,u,foe),u)):
                    if committed >= health(enemies[foe]):
                        break
                    old_target = screen.attack_target(old,helper)
                    if old_target in enemies and old_target != foe and screen.legal_shot(state,helper,old_target) and health(enemies[old_target]) <= screen.combat.attack_budget(state,helper,old_target):
                        continue
                    old[screen.index(helper)] = screen.attack(foe)
                    committed += screen.combat.attack_budget(state,helper,foe)
                if old == orders or committed * 2 < health(enemies[foe]):
                    continue
                return old, dict(owner=owner, helpers=shooters, threat=foe, expected_volley=round(committed,2))
            if mode not in ("rotate", "wait"):
                raise ValueError(mode)
            if unit["weapon_cooldown_loops"] <= 8 and any(screen.legal_shot(state,owner,e) for e in enemies):
                continue
            for helper in sorted(shooters, key=lambda u: (-fraction(allies[u]), u)):
                h = allies[helper]
                if fraction(h) < .55 or math.dist(unit["position"],h["position"]) > 6:
                    continue
                initial = math.dist(unit["position"],near)
                def exposure(pos):
                    return sum(math.dist(pos,enemies[e]["position"]) <= REACH[enemies[e]["unit_type_id"]]+enemies[e]["radius"]+unit["radius"] for e in enemies)
                paths = [(exposure(pos),-math.dist(pos,near),a) for a,pos in screen.destinations(state,owner)
                         if math.dist(pos,near) > max(initial+.3,math.dist(h["position"],near)+.1)]
                if not paths:
                    continue
                risk, _, action = min(paths)
                if risk > exposure(unit["position"]):
                    continue
                old[screen.index(owner)] = 1 if mode=="wait" else action
                old[screen.index(helper)] = screen.attack(foe)
                if old != orders:
                    return old, dict(owner=owner,helpers=[helper],threat=foe,move=action,
                                     exposure_now=exposure(unit["position"]),exposure_projected=risk)
    return orders, None


class TeamPolicy:
    def __init__(self,variant):
        self.variant=variant
        self.base=screen.split.TeamPolicy("split_muster")
        self.used=False

    def act(self,payload,base_actions):
        orders=self.base.act(payload,base_actions)
        self.telemetry=dict(self.base.telemetry)
        if self.used:
            return orders
        updated, occurrence=rescue_candidate(payload["state"],orders,self.variant)
        if occurrence:
            self.used=True
            self.telemetry["intervention"]=dict(occurrence,baseline=orders,mode=self.variant)
        return updated
