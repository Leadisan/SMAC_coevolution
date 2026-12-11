"""Deployable one-step Protoss alternatives using only the current shared game observation."""
from ctypes import CDLL, POINTER, c_double, c_int
from pathlib import Path
import sys

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[3]
sys.path.insert(0, str(ROOT / "artifacts/races_20261121/specialist"))
import giant_cover_switch
from micro import Track
import math
import itertools

KINDS = {73: 1, 74: 2, 4: 3}
MODES = {"shot_history": 3,"shot_history_safe": 4}


class Estimator:
    """Estimate time until the next opposing shot from public health changes and geometric reach."""
    def __init__(self):
        self.cooldowns={}
        self.previous={}
        self.former={}
    def update(self,live,foes,follow):
        remaining={a:max(0.,self.previous.get(a,u["health"]+u["shield"])-u["health"]-u["shield"]) for a,u in live.items()}
        cd={e:max(0.,self.cooldowns.get(e,0.)-8) for e in foes}
        available=set(e for e in foes if cd[e]<=7)
        for a in sorted(live,key=lambda k:-remaining[k]):
            if remaining[a]<3: continue
            ally=live[a];choices=[]
            for e in sorted(available):
                v=foes[e]; kind=v['unit_type_id']; gap=math.dist(ally['position'],v['position'])-ally['radius']-v['radius']-{4:7,73:.1,74:6}[kind]
                if gap>2.4:continue
                dmg=(16 if kind==73 else (30 if ally['unit_type_id']==73 else 20) if kind==4 else (13 if ally['unit_type_id']==73 else 18))
                if ally['shield']<=0: dmg-=2 if kind in (4,73) else 1
                cost=2.4*max(0.,gap)+1.8*(follow.get(e)!=a)+.2*cd[e]
                choices.append((e,dmg,cost))
            best=(remaining[a],())
            for k in range(1,len(choices)+1):
                for sub in itertools.combinations(choices,k):
                    ids=tuple(q[0] for q in sub)
                    score=abs(sum(q[1] for q in sub)-remaining[a])+sum(q[2] for q in sub)+.25*k
                    if score<best[0]:best=(score,ids)
            for e in best[1]:
                available.discard(e);cd[e]={4:24,73:19.2,74:29.92}[foes[e]['unit_type_id']]-4.
        self.previous={a:u['health']+u['shield'] for a,u in live.items()}
        self.cooldowns=cd
        return cd


class Option:
    def __init__(self, variant):
        self.mode = MODES[variant]
        self.estimator=Estimator()
        self.pursuit = Track()
        self.lib = CDLL(str(HERE / "clock_model.so"))
        self.lib.select_protoss.argtypes = [POINTER(c_double), POINTER(c_int), POINTER(c_int),
                                            POINTER(c_int), c_int, POINTER(c_int), POINTER(c_double)]
        self.telemetry = {}

    def act(self, state, incumbent_actions):
        live = {k: u for k,u in state["allies"].items() if u["alive"]}
        foes = state["visible_enemies"]
        self.pursuit.update(state)
        estimates=self.estimator.update(live,foes,self.pursuit.follow)
        result = list(incumbent_actions)
        self.telemetry = {"events": {}}
        if not foes or not live:
            return result
        contact = min(row["distance"] for a in live for row in state["relations"][a].values())
        if contact > 9 or (self.mode == 1 and len(live)>3):
            return result
        board = (c_double*70)()
        allowed = (c_int*55)()
        follow = (c_int*5)(*[-1]*5)
        stay = (c_int*5)(*incumbent_actions)
        out = (c_int*5)()
        advantage = c_double()
        for side, units in ((0,live),(5,foes)):
            for key, u in units.items():
                i = int(key[1:])
                start = (side+i)*7
                board[start:start+7] = [*u["position"],u["health"],u["shield"],
                                         u["weapon_cooldown_loops"] if side==0 else estimates[key],
                                         KINDS[u["unit_type_id"]],u["radius"]]
                if side:
                    follow[i] = int(self.pursuit.follow[key][1:])
                else:
                    allowed[11*i+1] = 1
                    for move in state["movement_candidates"][key]:
                        allowed[11*i+int(move)] = 1
                    for e, row in state["relations"][key].items():
                        if row["smac_attack_available"]:
                            allowed[11*i+6+int(e[1:])] = 1
        self.lib.select_protoss(board,allowed,stay,follow,self.mode,out,advantage)
        for i, action in enumerate(out):
            if action != result[i]:
                assert allowed[11*i+action]
                self.telemetry["events"]["u"+str(i)] = [result[i],action]
                result[i] = action
        self.telemetry["estimated_gain"] = round(advantage.value,3)
        return result


class TeamPolicy:
    def __init__(self, variant):
        self.original = giant_cover_switch.TeamPolicy("giant_cover_switch")
        self.option = Option(variant)
        self.telemetry = {}

    def act(self, payload, base_actions):
        before = self.original.act(payload,base_actions)
        final = self.option.act(payload["state"],before)
        self.telemetry = self.option.telemetry
        return final
