"""Copy of the frozen forward-model entry (protoss95_20261124/skills/policy.py) loading a build whose
intervention threshold can be set from outside. Default settings reproduce the frozen build."""
from ctypes import CDLL, POINTER, c_double, c_int
from pathlib import Path
import sys

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[3]  # this copy sits one level deeper than the frozen entry
sys.path.insert(0, str(ROOT / "artifacts/races_20261121/specialist"))
import giant_cover_switch
from micro import Track

KINDS = {73: 1, 74: 2, 4: 3}
MODES = {"volley_clock": 0, "peel_clock": 1, "forward_model": 2}


class Option:
    def __init__(self, variant):
        self.mode = MODES[variant]
        self.pursuit = Track()
        self.lib = CDLL(str(HERE / "combat_glm2.so"))
        import opening_config
        knobs = opening_config.CONFIG.get('p') or {}
        for symbol, key in (('glm_threshold', 'fmt'), ('glm_w_hp', 'f_hp'), ('glm_w_shots', 'f_shots'), ('glm_w_change', 'f_change'), ('glm_length', 'f_len')):
            if key in knobs:
                c_double.in_dll(self.lib, symbol).value = float(knobs[key])
        self.lib.select_protoss.argtypes = [POINTER(c_double), POINTER(c_int), POINTER(c_int),
                                            POINTER(c_int), c_int, POINTER(c_int), POINTER(c_double)]
        self.telemetry = {}

    def act(self, state, incumbent_actions):
        live = {k: u for k,u in state["allies"].items() if u["alive"]}
        foes = state["visible_enemies"]
        self.pursuit.update(state)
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
                                         u["weapon_cooldown_loops"] if side==0 else 0,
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
