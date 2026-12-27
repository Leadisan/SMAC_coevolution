"""Post-hoc attribution within the R3 fixed program for 8200. Do not use for selection."""
import json,time
import torch
from pathlib import Path
from .pair_probe import LOCK,PANEL
from .live import REPORT
from .supervise import OUT,seed_dir,read,save_json,require,sha,now,log,counts
from .run_v15 import DisjointPortLedgerEnv,_next_ledger_dir,eval_v15_program,assert_paired,load_panel_v15

def main():
    d=seed_dir(8200)
    spec=read(LOCK)["design"]["pairs"]["8200"]
    a,b=spec["skill_a"],spec["skill_b"]
    prog=spec["program"]
    target=spec["parents"][0]
    programs={}
    for key,keep in [("10","pre_contact"),("01","any")]:
        p=json.loads(json.dumps(prog))
        n=0
        for rule in p["tactical_rules"]:
            for act in rule["assignments"]:
                if act["skill_id"]==a and rule["when"]["phase"]!=keep:
                    act["skill_id"]=target
                    n+=1
        require(n==1,"unexpected assignment count")
        programs[key]=p
    out=d/"placement_probe"
    cfg=dict(at=now(),primary_probe=sha(LOCK),code=sha(__file__),programs=programs,
             purpose="post-hoc R2 activation location, holding R3 specialist enabled independently within A and B")
    if not (out/"protocol.json").exists():save_json(out/"protocol.json",cfg)
    else:require(read(out/"protocol.json")["programs"]==programs,"design drift")
    torch.set_num_threads(1)
    gpu=torch.device("cuda:1")
    torch.cuda.set_device(gpu)
    rows=["# 8200 的集合技能在哪里产生损失","",
        "这是看到第一组四格结果后做的开发诊断。第三轮的后撤技能始终开启。把第二轮集合技能分成两个调用位置，各自切换到原前排技能或第二轮新技能。部署条件、角色与目标保持原样。","",
        "|阶段|两处都用原技能|仅集合用新技能|仅掩护用新技能|两处都用新技能|集合位置单独贡献|掩护位置单独贡献|",
        "|---|---:|---:|---:|---:|---:|---:|"]
    for phase in ["phase_a_specialist","phase_b_coadapt"]:
        f=d/"arm_bicoskill"/("r3_"+b)/phase/"train_receipt.json"
        while not f.exists():time.sleep(15)
        receipt=read(f)
        ck=Path(receipt["final_ckpt"])
        require(sha(ck)==receipt["final_sha"],"weight mismatch")
        dest=out/phase
        todo=[k for k in programs if not (dest/(k+".json")).exists()]
        if todo:
            vec=DisjointPortLedgerEnv(10,_next_ledger_dir(d,"positions_"+phase),82004500,port_slot_offset=90)
            try:
                for k in todo:
                    y=eval_v15_program(vec,load_panel_v15(PANEL),programs[k],spec["slots"]["11"],ck,device=gpu)
                    y["weights"]=sha(ck)
                    save_json(dest/(k+".json"),y)
                    log(phase,k,y["wins"])
            finally:
                vec.close()
        old=d/"pair_probe"/phase
        while not (old/"stats.json").exists():time.sleep(15)
        ev=[read(old/"01.json"),read(dest/"10.json"),read(dest/"01.json"),read(old/"11.json")]
        for e in ev:
            assert_paired(ev[0],e)
            require(sha(ck)==e["weights"],"placement weights")
        x=[e["wins"] for e in ev]
        stats=dict(ordered_wins=x,rally_alone=x[1]-x[0],cover_alone=x[2]-x[0],
                   rally_given_cover=x[3]-x[2],cover_given_rally=x[3]-x[1],
                   interaction=x[3]-x[2]-x[1]+x[0])
        save_json(dest/"stats.json",stats)
        log(phase,stats)
        label="专精" if phase.startswith("phase_a") else "联合适应"
        rows.append(f"|{label}|"+'|'.join(map(str,x))+f"|{stats['rally_alone']:+}|{stats['cover_alone']:+}|")
    rows+=["","每格 120 个相同确认集开局。单独贡献以两个位置都使用原技能为参照，单位为净胜局。两处调用可以影响彼此，不应把两个单独差值直接相加。这里没有以这些结果替换主实验部署。","",
           "[四格诊断](PAIRS.md) · [位置替换记录](../../runs/bicoskill_v15_gpt/seed_8200/placement_probe/protocol.json)"]
    (REPORT/"PLACEMENT.md").write_text("\n".join(rows)+"\n")

if __name__=="__main__":main()
