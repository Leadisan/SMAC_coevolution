"""Let one recently damaged unit move toward friendly support in Protoss 5v5."""
import hashlib
import importlib.util
import math
from pathlib import Path

BASE = Path(__file__).with_name("policy.py")
assert hashlib.sha256(BASE.read_bytes()).hexdigest() == "8a37c64dc4b25f41dd4e6f321fa1071d4fdb592027ee8c0860c33f56ba8fdac6"
spec = importlib.util.spec_from_file_location("verified_team_tactics", BASE)
base = importlib.util.module_from_spec(spec)
spec.loader.exec_module(base)


class TeamPolicy:
    def __init__(self, variant):
        if variant != "cover_fire":
            raise ValueError(variant)
        self.team = base.TeamPolicy("kite")
        self.prior_loss = {}
        self.owner = None
        self.remaining = 0
        self.lockout = 0
        self.telemetry = {}

    def _choose(self, state, owner):
        unit = state["allies"][owner]
        origin = unit["position"]
        enemies = state["visible_enemies"]
        helpers = [aid for aid,u in state["allies"].items() if aid != owner and u["alive"]]
        threats = []
        for eid,enemy in enemies.items():
            r = state["relations"][owner][eid]
            short = base.species(enemy) == "zealot"
            if not r["in_enemy_weapon_range"] and not (short and r["distance"] < 3.4):
                continue
            can_help = [aid for aid in helpers if state["relations"][aid][eid]["smac_attack_available"]]
            if not can_help:
                continue
            soon = sum(state["allies"][aid]["weapon_cooldown_loops"] <= state["step_mul"] for aid in can_help)
            score = (1 + len(can_help) + .5*soon)/(1 + .12*r["distance"] + .0035*enemy["effective_health"])
            threats.append((score, eid, can_help))
        if not threats:
            return None
        _, target, can_help = max(threats)
        target_xy = enemies[target]["position"]
        # Take the receiving side of the team as the rendezvous point.
        protected_side = sorted(can_help, key=lambda a: math.dist(state["allies"][a]["position"],target_xy), reverse=True)[:2]
        center = [sum(state["allies"][a]["position"][j] for a in protected_side)/len(protected_side) for j in (0,1)]
        def pressure(pos):
            total = 0.
            for _,eid,_ in threats:
                enemy = enemies[eid]
                d = math.dist(pos, enemy["position"])
                radius = 3.5 if base.species(enemy)=="zealot" else 7.
                total += max(0.,radius - d)
            return total
        best = None
        for action in state["movement_candidates"][owner]:
            dest = base.predicted_move(state,owner,action)["destination"]
            toward_helpers = math.dist(origin,center)-math.dist(dest,center)
            away = math.dist(dest,target_xy) - math.dist(origin,target_xy)
            relief = pressure(origin)-pressure(dest)
            if toward_helpers < .10 or away < .05 or relief <= 0:
                continue
            score = relief + .6*toward_helpers
            if best is None or score > best[0]:
                best = (score,int(action))
        if best is None:
            return None
        return best[1], target, can_help

    def act(self, payload, base_actions):
        actions = self.team.act(payload,base_actions)
        state = payload["state"]
        living = {a:u for a,u in state["allies"].items() if u["alive"]}
        loss = {a:(u["health_lost_since_previous_decision"]+u["shield_lost_since_previous_decision"]) /
                   (u["max_health"]+u["max_shield"]) for a,u in living.items()}
        eligible = [a for a,u in living.items() if self.prior_loss.get(a,0)>0 and loss[a]>0
                    and self.prior_loss[a]+loss[a]>=.13
                    and u["effective_health"]/(u["max_health"]+u["max_shield"])<=.77]
        ordered = sorted(eligible, key=lambda a:self.prior_loss[a]+loss[a], reverse=True)
        self.prior_loss = loss
        self.telemetry = {"active":False,"qualified":len(eligible)}
        if self.remaining and self.owner not in living:
            self.remaining,self.lockout = 0,2
        if self.remaining:
            candidates = [self.owner]
        elif self.lockout:
            self.lockout -= 1
            return actions
        else:
            candidates = ordered
        for owner in candidates:
            escort = self._choose(state,owner)
            if escort is None:
                continue
            move,target,can_help = escort
            if not self.remaining:
                self.owner,self.remaining = owner,3
            actions[int(owner[1:])] = move
            for helper in can_help:
                actions[int(helper[1:])] = 6+int(target[1:])
            self.telemetry = {"active":True,"owner":owner,"target":target,"helpers":can_help,"remaining":self.remaining}
            self.remaining -= 1
            if not self.remaining:
                self.lockout = 2
            return actions
        if self.remaining:
            self.remaining,self.lockout = 0,2
        return actions
