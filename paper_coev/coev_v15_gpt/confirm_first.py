"""Independent first-demand replication on dev_confirm_120. No updates or model selection."""
import torch
from pathlib import Path
from .run_v15 import (
    load_panel_v15, seed_dir, read, require, save_json, sha, assert_paired, eval_v15_program,
    DisjointPortLedgerEnv, _next_ledger_dir,
)
from .supervise import OUT, SEEDS, now, log, inputs, counts
from .report import uncertainty
from .first_result import summarize,initial,REPORT
from .diagnostic import compare

PANEL="dev_confirm_120"
CONTRACT=OUT/"confirmation_design.json"


def lock():
    inputs()
    panel=load_panel_v15(PANEL)
    ck={}
    for s in SEEDS:
        d=seed_dir(s)
        q=d/"diagnostic_r1"
        a=read(q/"phase_a_summary.json")
        b=read(q/"parent_summary.json")
        require(a["program"]==b["program"],"program difference")
        (tr,)=(d/"arm_bicoskill").glob("r1_*/phase_a_specialist/train_receipt.json")
        p=read(tr)["final_ckpt"]
        k=read(d/"k0/state.json")
        require(sha(p)==a["checkpoint_sha"] and sha(k["k0_ckpt"])==b["checkpoint_sha"],"model mismatch")
        ck[str(s)]=dict(base=k["k0_conf_path"],base_sha=sha(k["k0_conf_path"]),
                        skill=a["skill"],program=a["program"],parent=dict(path=k["k0_ckpt"],sha=b["checkpoint_sha"],slots=b["skill_to_slot"]),
                        phase_a=dict(path=p,sha=a["checkpoint_sha"],slots=a["skill_to_slot"]))
    plan=dict(panel=panel["sha256"],seeds=ck,code=sha(__file__),
              primary="Phase A - parent, same first deployment, all 120 confirm openings per seed. No tuning or phase B. Compare against explore delta separately.",
              secondary="Parent - baseline, combined change; onset opportunity subgroup from initial public state only. Dev diagnostic only.")
    if CONTRACT.exists():
        require(read(CONTRACT)==plan,"diagnostic plan drift")
    else:
        save_json(CONTRACT,plan)
    return plan


def run(plan):
    panel=load_panel_v15(PANEL)
    gpu=torch.device("cuda:2")
    torch.cuda.set_device(gpu)
    torch.set_num_threads(1)
    for s in SEEDS:
        x=plan["seeds"][str(s)]
        d=seed_dir(s)
        out=d/"diagnostic_r1/confirm"
        todo=[k for k in ("parent","phase_a") if not (out/f"{k}.json").exists()]
        if not todo:continue
        log("replication starting",s)
        led=_next_ledger_dir(d,"first_confirm")
        vec=DisjointPortLedgerEnv(10,led,s*10000+4500,port_slot_offset=150)
        try:
            games=0
            for k in todo:
                r=x[k]
                require(sha(r["path"])==r["sha"],"weight drift")
                y=eval_v15_program(vec,panel,x["program"],r["slots"],Path(r["path"]),device=gpu)
                assert_paired(read(x["base"]),y)
                y["design_sha"]=sha(CONTRACT)
                y["ledger"]=str(led)
                save_json(out/f"{k}.json",y)
                games+=sum(e["ep_len"] for e in y["episodes"])
                log("complete",s,k,y["n"],y["wins"])
        finally:
            vec.close()
        require(counts(led)["dev_eval"]==games,"diagnostic ledger differs")


def report(plan):
    results={}
    for panel in ("explore","confirm"):
        entries={}
        variants={"head":[],"deployment":[],"combined":[]}
        reference=None
        for s in SEEDS:
            x=plan["seeds"][str(s)]
            d=seed_dir(s)
            q=d/"diagnostic_r1"
            if panel=="confirm":q=q/"confirm"
            base=read(d/f"k0/k0_{panel}_120.json")
            p=read(q/"parent.json")
            a=read(q/"phase_a.json")
            if panel=="confirm":
                require(p["design_sha"]==a["design_sha"]==sha(CONTRACT),"bad confirmation")
            assert_paired(base,a)
            assert_paired(base,p)
            if reference is not None:assert_paired(reference,base)
            reference=base
            subset=[i for i,e in enumerate(base["episodes"]) if initial(e)=="spread_pre"]
            require(all(initial(e)==initial(b)==initial(c) for e,b,c in zip(base["episodes"],p["episodes"],a["episodes"])),"nonopening stratum")
            r=dict(wins=[z["wins"] for z in [base,p,a]],n=base["n"],n_pre=len(subset))
            for name,v,u in [("head",p,a),("deployment",base,p),("combined",base,a)]:
                variants[name].append([int(y["won"])-int(z["won"]) for z,y in zip(v["episodes"],u["episodes"])])
                r[name]=dict(all=compare(v,u,x["skill"],"none"),opportunity=summarize(v,u,subset))
            entries[s]=r
        results[panel]=dict(by_seed=entries,intervals={name:uncertainty(rows) for name,rows in variants.items()})
    save_json(OUT/"first_replication.json",results)
    rows=["# 在另一批开局上复核第一轮技能学习","",
          "三个种子分别固定第一轮 GPT 部署和训练完成的 56,000 步专精权重。原技能组和新技能组的角色、对象、触发时机、队友和共享主干均保持一致。部署组仅调用原前排技能头，专精组调用新头。","",
          "探索集用于提出需求，确认集的这一复核方案在看到探索结果后确定。确认集未进入第一份需求生成，也未用来挑选本次对比的专精模型。主实验仍会使用确认集选部署，所以两份结果都属于开发证据。","",
          "[复核方案](../../runs/bicoskill_v15_gpt/confirmation_design.json) · [逐种子数据](../../runs/bicoskill_v15_gpt/first_replication.json) · [参数差异](../../runs/bicoskill_v15_gpt/first_head_check.json) · [主实验进度](LIVE.md)",""]
    for tag,title in [("explore","探索集"),("confirm","确认集")]:
        tab=results[tag]
        rows+=["## "+title,"","|训练种子|原基座|只改部署|换上专精头|专精救回|专精损失|专精齐整接敌净增|","|---|---:|---:|---:|---:|---:|---:|"]
        values=[]
        for s,r in tab["by_seed"].items():
            h=r["head"]["all"]
            f=h["stage"]["reached_F1_cohesive_contact"]
            values.append([*r["wins"],h["saved"],h["broken"],f["after"]-f["before"]])
        for s,v in zip([*SEEDS,"合计"],values+[[sum(c) for c in zip(*values)]]):
            n=120 if s!="合计" else 360
            rows+=[f"|{s}|"+'|'.join([f"{q}/{n}" for q in v[:3]]+[str(q) for q in v[3:]])+"|"]
        rows+=[""]
        for k,lbl in [("deployment","只改部署"),("head","固定部署更换新头"),("combined","两步合计")]:
            x=tab["intervals"][k]
            lo,hi=x["seed_and_case_ci95"]
            rows+=[f"- {lbl}的胜率差为 {x['mean_pp']:+.2f} 个百分点，双向重采样区间为 [{lo:+.2f}, {hi:+.2f}]。"]
        win0,win1,n=[sum(r["head"]["opportunity"][k] for r in tab["by_seed"].values()) for k in ("wins0","wins1","n")]
        rows+=["",f"初始处于分散且未接敌的 {n} 次结果中，固定部署替换技能头后由 {win0} 胜变为 {win1} 胜。",""]
    rows+=["## 证据边界","","每个面板有 120 个独立编号的开局，三个训练种子共用开局。区间对种子和开局分别重采样 20,000 次，取 2.5% 和 97.5% 分位数。仅有三个种子，区间用于观察不确定性。第一项需求由两组共享，因此它的收益不能归为多轮反馈的独立收益。"]
    t=REPORT/"REPLICATION.tmp"
    t.write_text("\n".join(rows)+"\n")
    t.replace(REPORT/"REPLICATION.md")
    log("replication report ready")

if __name__=="__main__":
    p=lock()
    run(p)
    report(p)
