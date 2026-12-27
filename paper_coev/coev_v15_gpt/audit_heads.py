"""Independently compare pre- and post-specialization actor parameters."""
from .run_v15 import load_v15_policy,torch,read,save_json,require,sha,Path
from .supervise import SEEDS,seed_dir,OUT

def difference(new,old):
    require(set(new)==set(old),"incompatible actor keys")
    return max(float((new[k].float()-old[k].float()).abs().max()) for k in new)

def audit(s):
    d=seed_dir(s)
    k=read(d/"k0/state.json")
    (p,)=(d/"arm_bicoskill").glob("r1_*/phase_a_specialist/train_receipt.json")
    r=read(p)
    ck=Path(r["final_ckpt"])
    require(sha(ck)==r["final_sha"] and sha(k["k0_ckpt"])==k["k0_sha"],"weights changed")
    old=load_v15_policy(Path(k["k0_ckpt"]),torch.device("cpu"))[0]
    new=load_v15_policy(ck,torch.device("cpu"))[0]
    parent=read(d/f"decisions/demand_s{s}_shared_first.json")["task"]["parent_skill_id"]
    src=k["skill_to_slot"][parent]
    dest=len(k["skill_to_slot"])
    frozen={key:difference(new.skill_heads[idx].state_dict(),old.skill_heads[idx].state_dict())
            for key,idx in k["skill_to_slot"].items()}
    diffs=[difference(m.state_dict(),n.state_dict()) for m,n in zip(new.trunk_and_cond_modules(),old.trunk_and_cond_modules()) if m.state_dict()]
    diffs.append(float((old.type_emb.detach()-new.type_emb.detach()).abs().max()))
    out=dict(new_vs_initial_parent_max=difference(new.skill_heads[dest].state_dict(),old.skill_heads[src].state_dict()),
             old_head_drift=frozen,trunk_drift=max(diffs),trainable_agent_steps=r["trainable_agent_steps"],
             actor_updates=r["actor_updates"],phase_a_model_sha=sha(ck),k0_sha=k["k0_sha"])
    require(not any(frozen.values()) and out["trunk_drift"]==0,"actor drift")
    return out

if __name__=="__main__":
    torch.set_num_threads(1)
    out={s:audit(s) for s in SEEDS}
    save_json(OUT/"first_head_check.json",out)
    for s,r in out.items():
        print(s,r["new_vs_initial_parent_max"],max(r["old_head_drift"].values()),r["trunk_drift"])
