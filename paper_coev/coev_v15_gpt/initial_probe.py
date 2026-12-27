"""Start the R1 parent ablation as soon as the 120 exploration games are complete."""
import sys
from pathlib import Path
from .run_v15 import (read,save_json,require,sha,torch,default_k0_program_v15,build_practice_program_v15,seed_dir,
                       DisjointPortLedgerEnv,_next_ledger_dir,eval_v15_program,load_panel_v15)
from .diagnostic import compare,now,log
from .supervise import SEEDS, inputs

def main(s):
    inputs()
    i=SEEDS.index(s)
    d=seed_dir(s)
    out=d/"diagnostic_r1"
    if (out/"parent_summary.json").exists():
        return
    k=read(d/"k0/k0_manifest.json")
    ck=Path(k["k0_ckpt"])
    require(sha(ck)==k["k0_sha"],"K0 hash")
    t=read(d/f"decisions/demand_s{s}_shared_first.json")["task"]
    sid=t["skill_name"]
    if not sid.startswith("sk_"):sid="sk_"+sid
    parent=t["parent_skill_id"]
    _,prog=build_practice_program_v15(default_k0_program_v15(),t,sid)
    slots=dict(k["skill_to_slot"])
    slots[sid]=slots[parent]
    before=read(d/"k0/k0_explore_120.json")
    dev=torch.device(f"cuda:{i}")
    torch.cuda.set_device(dev)
    torch.set_num_threads(1)
    env=DisjointPortLedgerEnv(10,_next_ledger_dir(d,"probe_parent"),s*10000+4500,port_slot_offset=120+10*i)
    try:
        x=eval_v15_program(env,load_panel_v15("dev_explore_120"),prog,slots,ck,device=dev)
    finally:
        env.close()
    q=compare(before,x,sid,t["partner_skill_id"])
    save_json(out/"parent.json",x)
    save_json(out/"parent_summary.json",dict(phase="parent",skill=sid,parent=parent,program=prog,
              skill_to_slot=slots,checkpoint_sha=sha(ck),dev_only=True,measured=q,time=now()))
    log("dev parent",s,q["wins_before"],q["wins_after"],q["saved"],q["broken"],q["executed_n"])

if __name__=="__main__":
    main(int(sys.argv[1]))
