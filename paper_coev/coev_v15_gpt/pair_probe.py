"""Development-only R2 by R3 head substitution when the R3 task names the incubated R2 skill."""
from pathlib import Path
import time
import numpy as np
import torch
from .supervise import OUT,SEEDS,seed_dir,sha,save_json,read,require,now,log,inputs,counts,free_gib
from .run_v15 import (load_panel_v15,assert_paired,build_practice_program_v15,eval_v15_program,
                       DisjointPortLedgerEnv,_next_ledger_dir)
from .live import REPORT

LOCK=OUT/"pair_probe_design.json"
PANEL="dev_confirm_120"
LABELS=["00","10","01","11"]


def prepare():
    inputs()
    pairs={}
    for s in SEEDS:
        d=seed_dir(s)
        specs=[read(d/f"decisions/demand_s{s}_bicoskill_r{i}.json")["task"] for i in [2,3]]
        m=[read(next(d.glob(f"arm_bicoskill/r{i}_*/round_complete.json")))["milestone"] for i in [1,2]]
        a,b=[r["skill_name"] if r["skill_name"].startswith("sk_") else "sk_"+r["skill_name"] for r in specs]
        if m[1]["archive_status"]!="INCUBATED" or specs[1]["partner_skill_id"]!=a:continue
        pa,pb=[r["parent_skill_id"] for r in specs]
        require(not ({pa,pb}&{a,b}),"parent overlaps treatment")
        first,_=build_practice_program_v15(m[0]["program"],specs[0],a)
        _,prog=build_practice_program_v15(m[1]["program"],specs[1],b,
                                            incubated_rules={a:(first,specs[0]["insert_priority"])})
        original=m[1]["skill_to_slot"].copy()
        original[b]=len(original)
        slots={}
        for k in LABELS:
            table=original.copy()
            if k[0]=="0":table[a]=original[pa]
            if k[1]=="0":table[b]=original[pb]
            slots[k]=table
        pairs[str(s)]=dict(skill_a=a,skill_b=b,parents=[pa,pb],program=prog,slots=slots,
                           prev_ckpt=m[1]["ckpt"],prev_hash=m[1]["sha"])
    require(len(pairs)>0,"no eligible pair")
    rec=dict(panel_sha=load_panel_v15(PANEL)["sha256"],pairs=pairs,source=sha(__file__),
             selection="R3 explicitly names the incubated R2 skill. Chosen after observing requests, before R3 game outcomes.",
             endpoint="All confirm games. R3 specialist (A) primary, joint co-adaptation (B) sensitivity. Fixed bindings, team roles, timing and all weights. Replace A/B by the corresponding active parent slot. No feedback or selection.",
             criterion="W11-W10-W01+W00. Conditional R2 net = W10-W00 vs W11-W01. Report co-use. Single-seed diagnostic only.")
    if not LOCK.exists():
        save_json(LOCK,dict(at=now(),design=rec))
    else:require(read(LOCK)["design"]==rec,"pair protocol drift")
    return rec


def run(s,x,phase):
    d=seed_dir(s)
    q=d/"pair_probe"/phase
    end=d/"arm_bicoskill"/("r3_"+x["skill_b"])/phase/"train_receipt.json"
    while not end.exists() or free_gib()<26:
        if (OUT/"sealed.json").exists():
            raise RuntimeError("diagnostic time window closed")
        time.sleep(15)
    r=read(end)
    ck=Path(r["final_ckpt"])
    require(sha(ck)==r["final_sha"],"ckpt drift")
    if phase.startswith("phase_a"):
        require(sha(r["init_ckpt"])==x["prev_hash"] and r["max_frozen_drift"]==0,"wrong specialist fork")
    dev=torch.device("cuda:3")
    torch.cuda.set_device(dev)
    missing=[k for k in LABELS if not (q/(k+".json")).exists()]
    if missing:
        log("starting",s,phase)
        led=_next_ledger_dir(d,"pair_probe_"+phase)
        vec=DisjointPortLedgerEnv(10,led,s*10000+4500,port_slot_offset=150)
        try:
            steps=0
            for lbl in missing:
                y=eval_v15_program(vec,load_panel_v15(PANEL),x["program"],x["slots"][lbl],ck,device=dev)
                steps+=y["steps"]["dev_eval"]
                y["protocol"]=sha(LOCK)
                y["weights"]=sha(ck)
                save_json(q/(lbl+".json"),y)
                log(phase,lbl,y["wins"],y["n"])
        finally:
            vec.close()
        require(counts(led)["dev_eval"]==steps,"bad native steps")
    ev=[read(q/(k+".json")) for k in LABELS]
    for e in ev:
        assert_paired(ev[0],e)
        require(e["protocol"]==sha(LOCK) and e["weights"]==sha(ck),"model or protocol mismatch")
    y=np.array([[int(e["won"]) for e in u["episodes"]] for u in ev])
    z=y[3]-y[2]-y[1]+y[0]
    tele=[e["planner_telemetry"] for e in ev[3]["episodes"]]
    a,b=x["skill_a"],x["skill_b"]
    both=sum(t["skill_step_counts"].get(a,0)>0 and t["skill_step_counts"].get(b,0)>0 for t in tele)
    joint=sum(any(a in f["sk"] and b in f["sk"] for f in t["public_step_digest"]) for t in tele)
    def before(t):
        idx=next((i for i,f in enumerate(t["public_step_digest"]) if b in f["sk"]),None)
        return idx is not None and any(a in f["sk"] for f in t["public_step_digest"][:idx])
    draws=np.random.default_rng(20261221).choice(z,(20000,len(z))).mean(1)
    results=dict(wins=y.sum(1).tolist(),n=len(z),both_used=both,both_same_step=joint,a_before_b=sum(before(t) for t in tele),
                 interaction_wins=int(z.sum()),interaction_pp=round(float(z.mean()*100),2),
                 interval_pp=np.round(np.quantile(draws,[.025,.975])*100,2).tolist(),
                 a_without_b=int((y[1]-y[0]).sum()),a_with_b=int((y[3]-y[2]).sum()),
                 b_without_a=int((y[2]-y[0]).sum()),b_with_a=int((y[3]-y[1]).sum()))
    save_json(q/"stats.json",results)
    log(phase,results)
    return results


def main():
    torch.set_num_threads(1)
    protocol=prepare()
    text=["# 暂存技能在搭档出现后是否升值","",
          "第三轮明确点名已暂存第二轮技能的训练种子符合条件。观察到需求后，先登记比较，再评估第三轮模型。每行固定同一个检查点、时机、触发条件、目标和角色，仅把相应技能头切回其父技能。","",
          "第二轮是近战向远程锚点集合，第三轮是受压后撤与掩护。00 为均用父技能，10 为仅保留第二轮新头，01 为仅保留第三轮新头，11 为均使用新头。每格 120 局。","",
          "|种子与阶段|00|10|01|11|无搭档时第二轮净胜|有搭档时第二轮净胜|交互差（局）|同局使用|先集合后掩护|",
          "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|"]
    for seed,x in protocol["pairs"].items():
        for phase in ["phase_a_specialist","phase_b_coadapt"]:
            v=run(int(seed),x,phase)
            name="专精" if phase.startswith("phase_a") else "联合适应"
            text.append(f"|{seed} {name}|"+'|'.join(map(str,v["wins"]))+
                        f"|{v['a_without_b']:+}|{v['a_with_b']:+}|{v['interaction_wins']:+}|{v['both_used']}|{v['a_before_b']}|")
    text+=["","交互差等于 11 − 10 − 01 + 00。正值表示本部署下搭档提高了另一技能的条件价值。主诊断使用专精版，联合适应版作敏感性检查。这里比较的是同一部署下两项新权重相对各自父技能的作用，不能直接等同于增删整条战术。","",
           "同局使用按 11 组实际调用记录统计。先集合后掩护要求第二轮技能在第三轮技能首次出现之前就已使用，基于每局前 120 步。只有一个符合条件的种子，使用的是开发确认集。本诊断不返回规划器，也不参与选版。","",
           "[事先固定的替换规则](../../runs/bicoskill_v15_gpt/pair_probe_design.json) · [专精版配对明细](../../runs/bicoskill_v15_gpt/seed_8200/pair_probe/phase_a_specialist/stats.json) · [联合适应版配对明细](../../runs/bicoskill_v15_gpt/seed_8200/pair_probe/phase_b_coadapt/stats.json)"]
    (REPORT/"PAIRS.md").write_text("\n".join(text)+"\n")

if __name__=="__main__":main()
