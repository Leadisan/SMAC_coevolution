"""Post-hoc development only. Separate inherited execution, deployment and newly learned heads."""
from pathlib import Path
import torch
from .supervise import SEEDS,OUT,seed_dir,read,save_json,now,require,sha,assert_paired,counts,log
from .run_v15 import DisjointPortLedgerEnv,_next_ledger_dir,eval_v15_program,load_panel_v15
from .live import REPORT
from .report import contrast

def get_paths(s,kind):
    d=seed_dir(s)
    arm=d/("arm_"+kind)
    r=read(arm/"state.json")
    base=read(d/"k0/k0_confirm_120.json")
    if kind=="bicoskill":
        initial=read(next(arm.glob("r3_*/evals/base_conf.json")))
        events=[r["round_logs"][-1]["replan"]]
    else:
        initial=read(arm/"final_eval/base_conf.json")
        events=r["plan_logs"]
    pre=initial
    for m in events:
        if m["selected"]!="keep_current":
            pre=read(d/"evals"/("replan_"+m["call_name"])/(m["selected"]+"_conf.json"))
    require(pre["wins"]==r["conf_wins"],"deployment score drift")
    slots=dict(r["skill_to_slot"])
    for i in [1,2,3]:
        rec=read(next(arm.glob(f"r{i}_*/dual_phase_receipt.json")))
        sid=rec["new_skill_id"]
        parent=rec["parent_skill_id"]
        require(slots[sid]==i+2 and slots[parent]<3,"unexpected parent ordering")
        slots[sid]=slots[parent]
    return r,base,initial,pre,slots


def main():
    out=OUT/"parent_ablations"
    sealed=read(OUT/"sealed.json")
    require(not (out/"results.json").exists(),"already complete")
    design=dict(method="Post-hoc dev_confirm only. Both arms. Each new ID maps to its parent head recursively until an original head is reached. Identical final weights, deployment, roles and timing.",seal=sha(OUT/"sealed.json"),source=sha(__file__))
    if not (out/"design.json").exists():save_json(out/"design.json",design)
    else:require(read(out/"design.json")==design,"diagnostic drift")
    gpu=torch.device("cuda:3")
    torch.cuda.set_device(gpu)
    torch.set_num_threads(1)
    result={}
    todo=[]
    for s in SEEDS:
        for kind in ["bicoskill","decoupled"]:
            x,base,initial,pre,slots=get_paths(s,kind)
            ck=x["final_ckpt"]
            require(sealed["weights"][ck]==sha(ck),"model changed")
            p=out/(kind+"_"+str(s)+".json")
            if not p.exists():todo.append((s,kind,slots,ck,x["program"],p))
            if kind=="bicoskill":
                q=out/("k0_final_"+str(s)+".json")
                base_state=read(seed_dir(s)/"k0/state.json")
                if not q.exists():todo.append((s,"k0_final",x["skill_to_slot"],ck,base_state["k0_program"],q))
    if todo:
        led=_next_ledger_dir(out,"confirm")
        vec=DisjointPortLedgerEnv(10,led,127835000,port_slot_offset=150)
        try:
            total=0
            for s,kind,slots,ck,program,p in todo:
                rec=eval_v15_program(vec,load_panel_v15("dev_confirm_120"),program,slots,Path(ck),device=gpu)
                total+=rec["steps"]["dev_eval"]
                rec["slots"]=slots
                rec["weights"]=sha(ck)
                save_json(p,rec)
                log("parents",s,kind,rec["wins"])
        finally:
            vec.close()
        require(counts(led)["dev_eval"]==total,"step mismatch")
    for s in SEEDS:
        result[s]={}
        for kind in ["bicoskill","decoupled"]:
            x,base,initial,pre,slots=get_paths(s,kind)
            parent=read(out/(kind+"_"+str(s)+".json"))
            require(parent["slots"]==slots and parent["weights"]==sha(x["final_ckpt"]),"identity")
            if kind=="bicoskill":
                initial=read(out/("k0_final_"+str(s)+".json"))
                require(initial["weights"]==sha(x["final_ckpt"]),"wrong old deployment")
            result[s][kind]=dict(wins=[e["wins"] for e in [base,initial,parent,pre]],head=contrast(pre,parent),timing_and_roles=contrast(parent,initial),changed_old=contrast(initial,base))
    save_json(out/"results.json",result)
    text=["# 换回原技能头后，两组表现如何","",
          "主比较揭晓后补做的开发诊断。三组都用 120 个确认开局。保留最终战术程序的触发、分工及目标，将新技能的调用映射到它的父技能，直至映射到同一最终网络中的基座技能。","",
          "|方法|种子|基座|最终权重沿用基座部署|最终部署用原技能头|实际最终部署|新技能头净胜|",
          "|---|---|---:|---:|---:|---:|---:|"]
    for label,kind in [("逐轮双向","bicoskill"),("预定课程","decoupled")]:
        points=[result[s][kind]["wins"] for s in SEEDS]
        for s,vals in zip([*SEEDS,"合计"],points+[[sum(row) for row in zip(*points)]]):
            text.append(f"|{label}|{s}|"+'|'.join(map(str,vals))+f"|{vals[-1]-vals[-2]:+d}|")
    text+=["","四列依次替换基座权重、战术程序和新技能头。步骤顺序会影响归因。最终权重中的共享主干与原技能可能都经过联合训练。只有最后两列的配对差在固定同一套最终战术下替换所有新技能头。开发选择偏差与训练随机性仍然存在。","",
           "[逐局配对结果](../../runs/bicoskill_v15_gpt/parent_ablations/results.json) · [预定主比较](PRIMARY.md)"]
    (REPORT/"PARENTS.md").write_text("\n".join(text)+"\n")

if __name__=="__main__":main()
