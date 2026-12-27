"""Strict episode resets in batches, preserving the native journals."""
from paper_coev.coev_v71.run_v71_1m import DisjointPortLedgerEnv, _next_ledger_dir
from paper_coev.coev_v9.paired import Pool
from paper_coev.protocol import assert_paired,save_json


def evaluate_panel(self,panel,policy_runner,*,column="dev_eval"):
    d=Pool.waves(self,panel,policy_runner,column)
    native=sum(e["ep_len"] for e in d["episodes"])
    if d["steps"][column]!=native or sum(d["steps"].values())!=native:
        raise RuntimeError("native step mismatch")
    return d


class LedgerBatches(DisjointPortLedgerEnv):
    evaluate_panel=evaluate_panel


class SixBatches(Pool):
    evaluate_panel=evaluate_panel


def pilot():
    from .run_v15 import seed_dir, default_k0_program_v15, load_panel_v15, eval_v15_program, read, require
    import torch
    import time
    torch.set_num_threads(1)
    dev=torch.device("cuda:3")
    torch.cuda.set_device(dev)
    d=seed_dir(8100)
    r=read(d/"k0/k0_manifest.json")
    trial=d/"batch_check"
    out=trial/"batch_dev_explore_120.json"
    if not out.exists():
        t=time.time()
        env=LedgerBatches(10,_next_ledger_dir(d,"batch_check"),81000200,port_slot_offset=80)
        try:
            x=eval_v15_program(env,load_panel_v15("dev_explore_120"),default_k0_program_v15(),r["skill_to_slot"],r["k0_ckpt"],device=dev)
            x["runtime_s"]=time.time()-t
            save_json(out,x)
            print("done",x["runtime_s"],x["n"])
        finally:
            env.close()
    x=read(out)
    ref=d/"k0/k0_explore_120.json"
    while not ref.exists():
        time.sleep(10)
    y=read(ref)
    assert_paired(x,y)
    diffs=[a["case_id"] for a,b in zip(x["episodes"],y["episodes"]) if a["won"]!=b["won"] or
           a["planner_telemetry"]!=b["planner_telemetry"] or a["ep_len"]!=b["ep_len"]]
    check=dict(n=x["n"],differences=diffs,strict_restart=True,native_steps=x["steps"],runtime_s=x["runtime_s"])
    save_json(trial/"parity.json",check)
    print("differences",len(diffs))
    require(not diffs,"batch dependence on identical paired pilot")

if __name__=="__main__":
    pilot()
