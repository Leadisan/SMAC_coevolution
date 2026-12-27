"""Independent early first-demand probe. Uses dev only, never used by the planner."""
import os
import time
import fcntl
from pathlib import Path
import torch
from .run_v15 import (
    STUDY_ROOT, load_panel_v15, seed_dir, read, require, save_json, sha, assert_paired,
    build_practice_program_v15, eval_v15_program, DisjointPortLedgerEnv, _next_ledger_dir,
)
from .supervise import SEEDS, now, log, free_gib

KEYS = ["reached_F1_cohesive_contact","reached_F2_sync_volley","reached_F3_mid_positive_trade"]


def compare(before, after, sid, partner):
    assert_paired(before,after)
    rows=list(zip(before["episodes"],after["episodes"]))
    def sub(rr):
        n=len(rr)
        n0=sum(int(a["won"]) for a,b in rr)
        n1=sum(int(b["won"]) for a,b in rr)
        saved=sum(int(b["won"] and not a["won"]) for a,b in rr)
        return dict(n=n,wins_before=n0,wins_after=n1,saved=saved,broken=n0+saved-n1,
                    delta_pp=round((n1-n0)*100/n,2) if n else None)
    def stage(rr):
        return {k:dict(before=sum(int(a["planner_telemetry"]["funnel"][k]) for a,b in rr),
                       after=sum(int(b["planner_telemetry"]["funnel"][k]) for a,b in rr),
                       added=sum(int(not a["planner_telemetry"]["funnel"][k] and b["planner_telemetry"]["funnel"][k]) for a,b in rr),
                       lost=sum(int(a["planner_telemetry"]["funnel"][k] and not b["planner_telemetry"]["funnel"][k]) for a,b in rr))
                for k in KEYS}
    def fired(x):return x["planner_telemetry"]["skill_step_counts"].get(sid,0)>0
    lost=[(a,b) for a,b in rows if not a["won"]]
    both_lost=[(a,b) for a,b in lost if not b["won"]]
    trig=[(a,b) for a,b in rows if fired(b)]
    co=sum(int(b["planner_telemetry"]["skill_step_counts"].get(partner,0)>0) for a,b in trig)
    joint=sum(int(any(sid in d["sk"] and partner in d["sk"] for d in b["planner_telemetry"]["public_step_digest"])) for a,b in trig)
    return dict(**sub(rows),stage=stage(rows),on_base_losses=dict(n=len(lost),stage=stage(lost)),
                on_both_losses=dict(n=len(both_lost),stage=stage(both_lost)),executed_n=len(trig),
                partner=partner,same_episode_co_use=co if partner!="none" else None,
                same_step_co_use_first120=joint if partner!="none" else None)


def probe(s,phase):
    d=seed_dir(s)
    out=d/"diagnostic_r1"
    done=out/f"{phase}_summary.json"
    if done.exists():
        return True
    task_file=d/f"decisions/demand_s{s}_shared_first.json"
    if not task_file.exists() or free_gib()<25:
        return False
    k0=read(d/"k0/state.json")
    task=read(task_file)["task"]
    sid=task["skill_name"]
    if not sid.startswith("sk_"):sid="sk_"+sid
    parent=task["parent_skill_id"]
    partner=task["partner_skill_id"]
    _,program=build_practice_program_v15(k0["k0_program"],task,sid)
    slots=dict(k0["skill_to_slot"])
    p=Path(k0["k0_ckpt"])
    raw=out/f"{phase}.json"
    if phase=="parent":
        # No change to the deployed assignment, role, target, dwell time or trigger.
        # Route the new ID to the exact initial parent head before PPO.
        slots[sid]=slots[parent]
        require(sha(p)==k0["k0_sha"],"K0 drift")
        before=read(Path(k0["k0_exp_path"]))
    else:
        rdir=d/"arm_bicoskill"/f"r1_{sid}"
        tr=rdir/"phase_a_specialist/train_receipt.json"
        if not tr.exists() or not (out/"parent.json").exists():
            return False
        rec=read(tr)
        require(rec["max_frozen_drift"]==0 and rec["native_env_steps"]==56000 and rec["freeze_trunk"],"bad A")
        p=Path(rec["final_ckpt"])
        require(sha(p)==rec["final_sha"],"phase A drift")
        slots[sid]=len(slots)
        before=read(out/"parent.json")
        official=rdir/"evals/prac_phaseA_exp.json"
        if official.exists() and not raw.exists():
            save_json(raw,read(official))
    if not raw.exists():
        log("dev probe",phase,s,sid,parent)
        gpu=torch.device("cuda:3")
        torch.cuda.set_device(gpu)
        vec=DisjointPortLedgerEnv(10,_next_ledger_dir(d,"probe_"+phase),s*10000+4500,port_slot_offset=150)
        try:
            after=eval_v15_program(vec,load_panel_v15("dev_explore_120"),program,slots,p,device=gpu)
            save_json(raw,after)
        finally:
            vec.close()
    after=read(raw)
    rr=compare(before,after,sid,partner)
    save_json(done,dict(phase=phase,skill=sid,parent=parent,program=program,skill_to_slot=slots,
                        checkpoint_sha=sha(p),dev_only=True,measured=rr,time=now()))
    log("dev paired",phase,s,sid,rr["wins_before"],rr["wins_after"],"saved",rr["saved"],"broken",rr["broken"],"fired",rr["executed_n"])
    return True


def main():
    torch.set_num_threads(1)
    with open(STUDY_ROOT/"logs/probe.lock","w") as f:
        fcntl.flock(f,fcntl.LOCK_NB|fcntl.LOCK_EX)
        while not (STUDY_ROOT/"sealed.json").exists():
            todo=[(s,p) for p in ("parent","phase_a") for s in SEEDS if not probe(s,p)]
            if not todo:
                log("all dev probes complete")
                return
            time.sleep(15)


if __name__=="__main__":
    main()
