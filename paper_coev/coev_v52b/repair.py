"""Single-factor V52 regroup repair. No blind games or training on the panel."""
import argparse
from collections import Counter
from pathlib import Path
import numpy as np
import torch

from paper_coev.coev_v5.ledger_env import LedgerEnv
from paper_coev.coev_v5.protocol_v5 import sha
from paper_coev.coev_v41.networks_v41 import train_v41_ppo
from paper_coev.coev_v52.run_v52_coev_main import CentroidRegroupEnv
from paper_coev.protocol import assert_paired, save_json, validate_panel
from .common import RUNS, V52, SHARED, evaluate, load, paired, read, require
from .stats import compare, holm

DIAG = RUNS/"v52b_frozen_diagnostic_1510"
OUT = RUNS/"v52b_upper_distance_1511"
PARENT = SHARED/"rg_v1/model_final.pt"
ORIGINAL = V52/"branches/F11/rg_v2/model_final.pt"
COMBAT = V52/"branches/F11/combat_r3/model_final.pt"
STEPS, SEED = 49152, 14000211


class SupportedRegroup(CentroidRegroupEnv):
    def __init__(self,*args,**kwargs):
        super().__init__(*args,**kwargs)
        self.counts = Counter()

    def _spread_spec(self,i):
        for _ in range(512):
            sp = self.factories[i].next_spec()
            xy = np.asarray(sp["ally_start_positions"],dtype=np.float64)
            d = float(np.linalg.norm(xy-xy.mean(axis=0),axis=1).max())
            if self.MIN_CENTROID_DIST <= d <= 14.:
                self.counts["accepted"] += 1
                return sp
            self.counts["above" if d>14 else "below"] += 1
        raise RuntimeError("no reset inside the intended deployment range")


def panel():
    p = validate_panel(read(DIAG/"panels/diagnostic.json"))
    require(p["sha256"]==read(DIAG/"protocol.json")["panel"],"panel drift")
    return p


def experiment(device):
    require(not OUT.exists(),"already started")
    old = read(ORIGINAL.parent/"train_log.json")["meta"]
    d = read(V52/"branches/F11/round2_P_D.json")["D"]
    require(SEED==old["seed"] and STEPS==old["env_steps_trained"]==d["train_new_regroup_steps"]
            and Path(old["init_ckpt"])==PARENT, "different parent or dose")
    require(d["regroup_dist_weight"]==1.5 and d["regroup_hp_penalty"]==1,"unexpected original contract")
    protocol = dict(seed=SEED,steps=STEPS,workers=16,panel=panel()["sha256"],program=sha(Path(__file__)),
                    parent=sha(PARENT),original=sha(ORIGINAL),combat=sha(COMBAT),
                    intervention="filter training requests to [4.5,14] maximum distance from initial team centroid",
                    estimand="Frozen F11 third-round combat, same original trigger and termination.",
                    primary=["team wins vs original v2","team wins vs none"],
                    secondary="Triggered local success vs original v2, paired. No blind data. Not a full new F11.")
    OUT.mkdir(exist_ok=False)
    save_json(OUT/"protocol.json",protocol)
    vec = LedgerEnv(16,OUT/"native_train",14000007)
    try:
        env = SupportedRegroup(vec,dist_weight=1.5,hp_penalty=1.)
        train_v41_ppo(env,OUT/"bounded","bounded_v2",total_env_steps=STEPS,regime="pure_reflect",
                      seed=SEED,device=device,init_ckpt=PARENT,ref_ckpt=None,override_logit_scale=1.,
                      goal_dim=5,state_goal_dim=3,hidden_dim=192,entity_dim=96,kl_coef_start=0.,
                      entropy_coef_start=.010,entropy_coef_end=.001,actor_lr=2.5e-4,actor_lr_end=4e-5,
                      critic_lr=6e-4,critic_lr_end=8e-5,clip_eps=.18,target_kl=.03,rollout_len=64,
                      chunk_len=16,ppo_epochs=5,warmup_critic_updates=2,log_interval_updates=8)
        ledger = vec.counts()
        require(ledger["skill_train"]==STEPS==sum(ledger.values()),"training step mismatch")
        save_json(OUT/"receipt.json",dict(ledger=ledger,requests=env.counts,model=sha(OUT/"bounded/model_final.pt")))
    finally:
        vec.close()
    vec = LedgerEnv(16,OUT/"native_eval",15120000)
    try:
        r = evaluate(vec,panel(),load(COMBAT),{"rg_v2":load(OUT/"bounded/model_final.pt")},"rg_v2")
        save_json(OUT/"bounded_eval.json",r)
        print("bounded measured",r["wins"],r["n"])
    finally:
        vec.close()


def summarize():
    protocol = read(OUT/"protocol.json")
    require(protocol["program"]==sha(Path(__file__)) and protocol["combat"]==sha(COMBAT),"input drift")
    results = {"bounded":read(OUT/"bounded_eval.json")}
    for v in ["rg_v2","none","rg_v1"]:
        results[v] = read(DIAG/f"evals/F11_{v}.json")
    for r in results.values():
        assert_paired(results["bounded"],r)
        require(r["panel_sha256"]==protocol["panel"],"panel mismatch")
    tests = {k:paired(results["bounded"],results[k]) for k in ["rg_v2","none","rg_v1"]}
    for k,p in holm({k:tests[k]["p"] for k in ["rg_v2","none"]}).items():
        tests[k]["holm_2"] = p
    success, reasons, mismatches = {}, {}, []
    for v,d in results.items():
        if v=="none":
            continue
        active = []
        for i,e in enumerate(d["episodes"]):
            t = e["planner_telemetry"]
            require(t["regroup_triggered"]==results["rg_v2"]["episodes"][i]["planner_telemetry"]["regroup_triggered"],
                    "different trigger")
            if t["regroup_triggered"]:
                require(t["option_result"] is not None,"missing skill terminal")
                active.append(t["option_result"])
            elif t["actions_sha256"]!=results["none"]["episodes"][i]["planner_telemetry"]["actions_sha256"]:
                mismatches.append((v,i))
        success[v] = [int(x["skill_success"]) for x in active]
        reasons[v] = dict(Counter(x["reason"] for x in active))
    out = dict(wins={k:d["wins"] for k,d in results.items()},team=tests,
               local_success={k:sum(y) for k,y in success.items()},termination=reasons,
               local_vs_v2=compare(success["bounded"],success["rg_v2"]),off_gate_mismatches=mismatches)
    save_json(OUT/"comparison.json",out)
    print(out)
    require(not mismatches,"unexpected changes outside gate")


if __name__=="__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--execute",action="store_true")
    ap.add_argument("--summarize",action="store_true")
    a = ap.parse_args()
    torch.set_num_threads(1)
    if a.execute:
        experiment(torch.device("cuda"))
    if a.summarize:
        summarize()
