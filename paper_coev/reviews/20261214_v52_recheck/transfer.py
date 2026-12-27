"""Version swaps at identical opening gates. Exploratory transition counts."""
from collections import defaultdict
import json
from audit import HERE, RUNS, assert_paired, check, compare

DIAG = RUNS/"v52b_frozen_diagnostic_1510/evals"
CAP = RUNS/"v52b_upper_distance_1511/bounded_eval.json"


def get(name):
    path = CAP if name=="bounded" else DIAG/(name+".json")
    return json.loads(path.read_text())


def calculate(old,new,disabled):
    ds = [get(x) for x in (old,new,disabled)]
    for d in ds:
        assert_paired(ds[0],d)
    switches = defaultdict(list)
    local = [[],[]]
    active = []
    for row in zip(*(x["episodes"] for x in ds)):
        plans = [e["planner_telemetry"] for e in row]
        check(not plans[-1]["regroup_triggered"],"bad control")
        check(plans[0]["regroup_triggered"]==plans[1]["regroup_triggered"],"bad gate")
        if not plans[0]["regroup_triggered"]:
            check(len({t["actions_sha256"] for t in plans})==len({e["won"] for e in row})==1,"nontrigger changes")
            continue
        outcomes = [e["won"] for e in row]
        active.append(outcomes)
        reasons = []
        for i,t in enumerate(plans[:2]):
            result = t["option_result"]
            local[i].append(int(result["skill_success"]))
            reasons.append(result["reason"])
        switches[" -> ".join(reasons)].append(outcomes)
    def totals(x):
        return dict(n=len(x),wins_old_new_none=[sum(v) for v in zip(*x)])
    return dict(arms=[old,new,disabled],triggered=totals(active),local_success=[sum(v) for v in local],
                paired_local=compare(local[1],local[0]),new_vs_old=compare(ds[1]["outcomes"],ds[0]["outcomes"]),
                new_vs_none=compare(ds[1]["outcomes"],ds[2]["outcomes"]),
                exploratory_transitions={k:totals(v) for k,v in switches.items()})


if __name__ == "__main__":
    data = {a:calculate(a+"_rg_v1",a+"_rg_v2",a+"_none") for a in ["F01","F11"]}
    data["repair"] = calculate("F11_rg_v2","bounded","F11_none")
    (HERE/"transfer.json").write_text(json.dumps(data,indent=2,sort_keys=True)+"\n")
    for k,s in data.items():
        print(k,s["local_success"],s["triggered"])
