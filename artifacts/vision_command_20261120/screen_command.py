"""SC2 upper-level screen, covering fire and counterattack on public observations."""
import importlib.util
import math
from pathlib import Path


ROOT = Path(__file__).resolve().parents[2]
PREVIOUS = ROOT / "artifacts/team_tactics_20261119"


def previous(stem):
    spec = importlib.util.spec_from_file_location("vision_previous_" + stem, PREVIOUS / (stem + ".py"))
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


split = previous("split_muster")
combat = previous("policy")


def index(actor):
    return int(actor[1:])


def attack(enemy):
    return 6 + index(enemy)


def position(state, actor):
    return state["allies"][actor]["position"]


def legal_shot(state, actor, enemy):
    relation = state["relations"][actor].get(enemy, {})
    return relation.get("smac_attack_available", False) and relation.get("in_weapon_range") is True


def destinations(state, actor):
    for action in state["movement_candidates"][actor]:
        action = int(action)
        yield action, combat.predicted_move(state, actor, action)["destination"]


def move_toward(state, actor, point, fallback, valid=lambda pos: True):
    origin = position(state, actor)
    options = [(math.dist(pos, point), action != fallback, action, pos)
               for action, pos in destinations(state, actor) if valid(pos)]
    if not options or min(options)[0] >= math.dist(origin, point) - 0.01:
        return 1, origin
    _, _, action, pos = min(options)
    return action, pos


def attack_target(orders, actor):
    action = orders[index(actor)]
    return "e" + str(action - 6) if action >= 6 else None


def incoming(state, actor):
    return [e for e, r in state["relations"][actor].items() if r["in_enemy_weapon_range"] is True]


class TeamPolicy:
    # An old withdrawal is no longer a reason to initiate a new engagement
    # indefinitely. 12 decisions allow several reloads at this control period.
    RETURN_LIMIT = 12

    def __init__(self, variant):
        if variant != "screen_command":
            raise ValueError(variant)
        self.incumbent = split.TeamPolicy("split_muster")
        self.front = self.rear = None
        self.phase = "baseline"
        self.age = 0
        self.retreat_at = None
        self.low_pressure = 0
        self.telemetry = {}

    def bind(self, state, live):
        zealots = [a for a in live if live[a]["unit_type_id"] == 73]
        ranged = [a for a in live if live[a]["unit_type_id"] in (4, 74)]
        if not zealots or not ranged:
            self.front = self.rear = self.retreat_at = None
            return False
        if self.front not in zealots or self.rear not in ranged:
            self.retreat_at = None
            self.low_pressure = 0
            self.front = max(zealots, key=lambda a: (live[a]["effective_health"],
                -min(math.dist(position(state,a), position(state,r)) for r in ranged), -index(a)))
            self.rear = min(ranged, key=lambda a: (live[a]["unit_type_id"] != 74,
                -live[a]["effective_health"], math.dist(position(state,a), position(state,self.front)), a))
        return True

    def record(self, phase, reason, target=None):
        self.telemetry.update(phase=phase, trigger=reason, target=target,
                              transition={"from": self.phase, "to": phase})
        self.phase = phase

    def scout(self, state, live, actions):
        front, rear = self.front, self.rear
        fpos, rpos = position(state, front), position(state, rear)
        backup = [position(state, a) for a in live if a not in (front, rear)]
        rear_close = not backup or min(math.dist(rpos, pos) for pos in backup) <= 4
        gap = math.dist(fpos, rpos)
        unit = live[front]
        fit = unit["weapon_cooldown_loops"] <= 0 or unit["health"] > .6*unit["max_health"]
        ev = self.telemetry["visible_evidence"]
        ev.update(gap=gap, reserve_near=rear_close, front_fit=fit)
        if gap > 3 or not rear_close or not fit:
            actions[index(front)] = 1
            if gap > 3 and rear_close:
                actions[index(rear)], _ = move_toward(state, rear, fpos, actions[index(rear)])
            elif not rear_close:
                point = min(backup,key=lambda x:math.dist(x,rpos))
                actions[index(rear)], _ = move_toward(state,rear,point,actions[index(rear)])
            self.record("scout", "wait_for_support")
            return
        point = state["search_location"]
        actions[index(front)], next_front = move_toward(state,front,point,actions[index(front)],
                                                       lambda p: math.dist(p,rpos) <= 3)
        rear_order = actions[index(rear)]
        pred_rear = dict(destinations(state,rear)).get(rear_order,rpos)
        if math.dist(next_front,pred_rear) > 3 or math.dist(pred_rear,point) < math.dist(next_front,point):
            options = [(math.dist(p,point), action!=rear_order, action) for action,p in destinations(state,rear)
                       if math.dist(p,next_front)<=3 and math.dist(p,point)>=math.dist(next_front,point)]
            actions[index(rear)] = min(options)[-1] if options else 1
        self.record("scout","supported_search" if actions[index(front)] != 1 else "screen_limit")

    def withdraw(self, state, actions, threats):
        front,rear = self.front,self.rear
        foe = state["visible_enemies"]
        fpos,rpos = position(state,front),position(state,rear)
        ready = state["allies"][rear]["weapon_cooldown_loops"] <= 2
        shootable = [e for e in threats if legal_shot(state,rear,e)]
        if not ready or not shootable:
            return "cover_cannot_fire"
        front_ready = state["allies"][front]["weapon_cooldown_loops"] <= state["step_mul"]
        if front_ready:
            finish = [e for e in foe if legal_shot(state,front,e)
                      and foe[e]["effective_health"] <= combat.attack_budget(state,front,e)]
            if finish:
                target = min(finish,key=lambda e:(e!=attack_target(actions,front),foe[e]["effective_health"],e))
                actions[index(front)] = attack(target)
                self.record("screen","finish_in_reach",target)
                return "finished"
        nearest = lambda p:min(math.dist(p,foe[e]["position"]) for e in threats)
        initial = nearest(fpos)
        reach = 6 if state["allies"][rear]["unit_type_id"]==74 else 7
        options = [(nearest(pos)-initial,-math.dist(pos,rpos),action==actions[index(front)],-action)
                   for action,pos in destinations(state,front)
                   if nearest(pos)-initial>=1 and math.dist(pos,rpos)<=reach+1]
        if not options:
            return "no_improving_route"
        gain,_,_,neg_action = max(options)
        target = min(shootable,key=lambda e:(e!=attack_target(actions,rear),foe[e]["effective_health"],e))
        actions[index(front)] = -neg_action
        actions[index(rear)] = attack(target)
        self.retreat_at = self.age
        self.low_pressure = 0
        self.telemetry["visible_evidence"].update(nearest_threat_distance_gain=round(gain,3))
        self.record("withdraw","cover_ready_and_route",target)
        return "executed"

    def act(self, payload, base_actions):
        state = payload["state"]
        actions = self.incumbent.act(payload,base_actions)
        live = {a:u for a,u in state["allies"].items() if u["alive"]}
        self.age += 1
        self.telemetry = dict(controller=self.incumbent.telemetry["controller"],base_orders=actions.copy(),
                              phase="baseline",scout=None,owner=None,cover=[],target=None,visible_evidence={})
        if not self.bind(state,live):
            self.record("baseline","no_mixed_pair")
            return actions
        front,rear=self.front,self.rear
        self.telemetry.update(scout=front,owner=front,cover=[rear])
        if self.incumbent.telemetry["controller"] == "muster_contact" and self.incumbent.controller.muster.phase != "combat":
            self.record("baseline","muster_in_progress")
            return actions
        if self.retreat_at is not None and self.age-self.retreat_at>self.RETURN_LIMIT:
            self.retreat_at=None
        enemies=state["visible_enemies"]
        if not enemies:
            self.low_pressure=0
            self.scout(state,live,actions)
            return actions
        unit=live[front]
        threats=incoming(state,front)
        rear_threats=incoming(state,rear)
        pressure=len(threats)
        hp_frac=unit["effective_health"]/(unit["max_health"]+unit["max_shield"])
        self.low_pressure=self.low_pressure+1 if self.retreat_at is not None and pressure<=1 else 0
        ev=self.telemetry["visible_evidence"]
        ev.update(front_threats=threats,rear_threats=rear_threats,pressure=pressure,
                  front_hp_fraction=round(hp_frac,4),low_pressure_ticks=self.low_pressure,
                  since_withdraw=None if self.retreat_at is None else self.age-self.retreat_at,
                  cover_cooldown=live[rear]["weapon_cooldown_loops"])
        shots = [e for e in enemies if legal_shot(state,rear,e)]
        if (self.retreat_at is not None and self.low_pressure>=3 and len(live)>=3 and hp_frac>=.5
            and live[rear]["weapon_cooldown_loops"]<=2):
            common=[e for e in shots if state["relations"][front][e]["smac_attack_available"]]
            if common:
                target=min(common,key=lambda e:(state["relations"][front][e]["distance"],e))
                actions[index(front)]=actions[index(rear)]=attack(target)
                self.retreat_at=None
                self.record("counter","pressure_eased_and_pair_ready",target)
                return actions
        danger=(pressure>=2 or unit["health"]<.35*unit["max_health"]
                or (unit["shield"]<=0 and unit["health"]<.5*unit["max_health"]))
        if danger:
            reason=self.withdraw(state,actions,threats)
            if reason not in ("finished","executed"):
                self.record("baseline",reason)
            return actions

        fpos,rpos=position(state,front),position(state,rear)
        gap=math.dist(fpos,rpos)
        reach=6 if live[rear]["unit_type_id"]==74 else 7
        front_target=attack_target(actions,front)
        target=(front_target if front_target in enemies else
                min(enemies,key=lambda e:(state["relations"][front][e]["distance"],e)))
        target_pos=enemies[target]["position"]
        nearby=state["relations"][rear][target]["distance"]<=reach+2
        rear_exposed=(target in rear_threats and math.dist(rpos,target_pos)<math.dist(fpos,target_pos))
        ev.update(gap=round(gap,3),support_near_range=nearby,rear_exposed=rear_exposed)
        if rear_exposed and live[rear]["weapon_cooldown_loops"]>state["step_mul"]:
            # Ask the existing frozen cooldown movement primitive to reposition;
            # accept only an endpoint that stays on target and reduces exposure.
            move=combat.cooldown_move(state,rear,target)
            if move is not None:
                pos=dict(destinations(state,rear))[move]
                if math.dist(pos,target_pos)>math.dist(rpos,target_pos):
                    actions[index(rear)]=move
        if (not nearby or gap>3 or rear_exposed) and not legal_shot(state,front,target):
            # A shared contact alone does not warrant a solo rush. If screening
            # while the ranged partner advances, keep a ready attack in reach.
            if actions[index(front)]<6 or not legal_shot(state,front,front_target):
                desired = rpos
                if gap<=3:
                    dx,dy=target_pos[0]-rpos[0],target_pos[1]-rpos[1]
                    d=max(math.hypot(dx,dy),.001)
                    desired=(rpos[0]+1.75*dx/d,rpos[1]+1.75*dy/d)
                actions[index(front)],_=move_toward(state,front,desired,actions[index(front)])
            self.record("screen","align_with_cover",target)
        else:
            self.record("screen","hold_supported_contact",target)
        return actions
