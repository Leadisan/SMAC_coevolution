"""Post-seal V15-G primary readout. Keep openings and training replicates distinct."""
from __future__ import annotations
from pathlib import Path
from collections import Counter
import numpy as np
from .supervise import (
    OUT, SEEDS, BLIND_PANELS, LOG, check_seed, inputs, now, status, jobs, counts,
    sha, seed_dir, read, save_json, require, load_panel_v15, assert_paired,
)
from .diagnostic import KEYS

FULL="bicoskill_v15_full"
DEC="decoupled"
LAB={FULL:"逐轮双向", DEC:"预定课程", "bicoskill_myopic":"短视筛选",
     "planning_only":"仅规划", "exploration_only":"固定课程", "gen_eq_600k":"单策略 PPO",
     "k0_reactive_180k":"共享基座","prim_reactive_0rl":"初始规则"}
NAMES=["自然分布","困难分散","阵容变化","包围","6v6"]
K0="k0_reactive_180k"
SYN=["synergy_00_k0_prog","synergy_10_skillA_only","synergy_01_partnerB_only","synergy_11_joint"]


def contrast(left,right):
    assert_paired(left,right)
    saved=sum(int(a["won"] and not b["won"]) for a,b in zip(left["episodes"],right["episodes"]))
    lost=saved+right["wins"]-left["wins"]
    return dict(n=left["n"],a=left["wins"],b=right["wins"],saved=saved,broken=lost,
                delta_pp=round((saved-lost)*100/left["n"],3))


def stages(x):
    return [sum(int(ep["planner_telemetry"]["funnel"][k]) for ep in x["episodes"]) for k in KEYS]+[x["wins"]]


def uncertainty(values, nboot=20000):
    """Resample complete case columns and seed rows independently; also conditional on these seeds."""
    delta=np.array(values,dtype=float)
    n,m=delta.shape
    rg=np.random.default_rng(20261220)
    both=[]
    case_only=[]
    for start in range(0,nboot,250):
        b=min(250,nboot-start)
        cols=rg.integers(0,m,(b,1,m))
        rows=rg.integers(0,n,(b,n,1))
        both.extend(100*delta[rows,cols].mean((1,2)))
        case_only.extend(100*delta.mean(0)[cols].mean((1,2)))
    def ci(vec):return [round(float(v),3) for v in np.percentile(vec,[2.5,97.5])]
    return dict(mean_pp=round(float(delta.mean()*100),3),seed_and_case_ci95=ci(both),fixed_seeds_case_ci95=ci(case_only),
                draws=nboot, unique_openings=m,training_seeds=n)


def checked_panel(s,panel,lock,lock_sha):
    d=seed_dir(s)
    source=load_panel_v15(panel)
    keys=list(lock["plans"]) if panel in BLIND_PANELS[:2] else list(LAB)
    cached={}
    out={}
    ref=None
    native=0
    for k in keys:
        lbl=lock["src_map"][k]
        require(lock["plans"][k]==lock["plans"][lbl],"alias drift")
        if lbl not in cached:
            a=read(d/"blind"/panel/(lbl+".json"))
            e=a["episodes"]
            require(a["panel_sha256"]==source["sha256"] and a["lock_sha256"]==lock_sha, "wrong panel/lock")
            require(len(e)==a["n"]==source["n_episodes"] and sum(int(x["won"]) for x in e)==a["wins"],"wrong summary")
            require([x["case_id"] for x in e]==[x["case_id"] for x in source["cases"]],"case order")
            require(sum(x["ep_len"] for x in e)==a["steps"]["test_eval"],"wrong native test steps")
            native+=a["steps"]["test_eval"]
            if ref is None:ref=a
            assert_paired(ref,a)
            cached[lbl]=a
        out[k]=cached[lbl]
    ledgers=sorted((d/"ledgers").glob("blind_"+panel+"*"))
    c=Counter()
    for f in ledgers:c.update(counts(f))
    require(c==Counter(test_eval=native),"test ledger mismatch: "+str((s,panel,native,c)))
    return out, native


def compare_panel(panel,seal):
    records={}
    openings=None
    deltas=[]
    for s in SEEDS:
        d=seed_dir(s)
        l=d/"test_lock.json"
        require(sha(l)==seal["lock_sha"][str(s)],"lock drift")
        ev,steps=checked_panel(s,panel,read(l),sha(l))
        if openings is not None:assert_paired(openings,ev[FULL])
        openings=ev[FULL]
        deltas.append([int(e["won"])-int(b["won"]) for e,b in zip(ev[FULL]["episodes"],ev[DEC]["episodes"])])
        rec=dict(primary=contrast(ev[FULL],ev[DEC]),versus={k:contrast(ev[FULL],ev[k]) for k in LAB if k!=FULL},
                 wins={k:v["wins"] for k,v in ev.items()},native_steps=steps)
        if all(k in ev for k in SYN):
            m=read(d/"arm_bicoskill/state.json")
            a=m["synergy_2x2_programs"]["skill_A_id"]
            b=m["synergy_2x2_programs"]["partner_B_ids"]
            active=[e["planner_telemetry"]["skill_step_counts"] for e in ev[FULL]["episodes"]]
            joint=[c for c in active if c.get(a,0)>0 and any(c.get(x,0)>0 for x in b)]
            for k,removed in zip(SYN,[[a]+b,b,[a],[]]):
                for e in ev[k]["episodes"]:
                    require(not any(e["planner_telemetry"]["skill_step_counts"].get(x,0)>0 for x in removed),"skill mask leaked")
            ys=[ev[k]["wins"] for k in SYN]
            rec["interaction"]=dict(wins_00_10_01_11=ys,interaction_wins=ys[3]-ys[2]-ys[1]+ys[0],co_use_n=len(joint),
                                    uses={sid:sum(int(c.get(sid,0)>0) for c in active) for sid in [a]+b})
            rec["card_control"]=contrast(ev["bicoskill_true_cards"],ev["bicoskill_shuffled_cards"])
            rec["stages"]={k:stages(ev[k]) for k in (K0,"bicoskill_r1","bicoskill_r2",FULL,DEC)}
            rec["transitions"]=[]
            for old,new in zip([K0,"bicoskill_r1","bicoskill_r2"],["bicoskill_r1","bicoskill_r2",FULL]):
                pairs=list(zip(ev[old]["episodes"],ev[new]["episodes"]))
                def changes(rr):
                    def flag(ep,k):return bool(ep["planner_telemetry"]["funnel"][k])
                    return dict(n=len(rr),added_lost={k:[sum(int(not flag(x,k) and flag(y,k)) for x,y in rr),
                                                      sum(int(flag(x,k) and not flag(y,k)) for x,y in rr)] for k in KEYS})
                rec["transitions"].append(dict(previous=old,next=new,all=changes(pairs),both_lost=changes([(x,y) for x,y in pairs if not x["won"] and not y["won"]])))
        records[s]=rec
    return dict(by_seed=records,stats=uncertainty(deltas))


def make_report():
    inputs()
    require(all(status(j)=="complete" for j in jobs(False)+jobs(True)),"incomplete experiment")
    seal=read(OUT/"sealed.json")
    require(seal["protocol_sha"]==sha(OUT/"protocol.json") and seal["design_sha"]==sha(OUT/"design.json"),"design drift")
    for path,h in seal["weights"].items():require(sha(Path(path))==h,"checkpoint drift")
    model_reports=Counter()
    for s in SEEDS:
        check_seed(s)
        for path in (seed_dir(s)/"calls").glob("*/accepted.json"):
            r=read(path)
            model_reports[str(r["model_reported"])]+=1
    tables={p:compare_panel(p,seal) for p in BLIND_PANELS}
    save_json(OUT/"paired_report.json",dict(at=now(),seal_sha=sha(OUT/"sealed.json"),model_reports=dict(model_reports),panels=tables))
    main=tables[BLIND_PANELS[0]]
    data=main["by_seed"]
    stats=main["stats"]
    def total(k,rows=data):return sum(v["wins"][k] for v in rows.values())
    def rate(k,rows=data):
        n=sum(v["primary"]["n"] for v in rows.values())
        return f"{total(k,rows)}/{n} ({total(k,rows)/n:.1%})"
    def interval(v):return f"[{v[0]:+.2f}, {v[1]:+.2f}]"
    lines=["# BiCoSkill V15-G 盲测报告","",
           f"逐轮双向 {rate(FULL)}，预定课程 {rate(DEC)}。平均差 {stats['mean_pp']:+.2f} 个百分点，按开局和训练种子分别重采样的 95% 区间为 {interval(stats['seed_and_case_ci95'])}。","",
           f"固定三个已训练模型对、只按开局重采样的 95% 区间为 {interval(stats['fixed_seeds_case_ci95'])}。三个训练种子共用 300 个开局，区间只供敏感性分析。", "",
           "|种子|逐轮双向|预定课程|救回|损失|差值（百分点）|","|---|---:|---:|---:|---:|---:|"]
    for s,r in data.items():
        q=r["primary"]
        lines.append(f"|{s}|{q['a']}/{q['n']}|{q['b']}/{q['n']}|{q['saved']}|{q['broken']}|{q['delta_pp']:+.2f}|")
    lines+=["","## 其余结果","","|方法|"+"|".join(NAMES)+"|","|---|"+"---:|"*5]
    for k,v in LAB.items():lines.append("|"+v+"|"+"|".join(rate(k,tables[p]["by_seed"]) for p in BLIND_PANELS)+"|")
    lines+=["","共享基座和仅规划均为 18 万步，初始规则没有学习。其余组均为 60 万步，含 2 万步示范。各组开发集评估开销可以不同。",
            "","## 自然分布上的机制诊断","","以下为每 300 局中分别达到各条件的局数。齐射就绪和中期存活与损伤是代理指标。","",
            "|种子|阶段|队形接敌|齐射就绪|中期条件|获胜|","|---|---|---:|---:|---:|---:|"]
    for s,r in data.items():
        for k,v in r["stages"].items():lines.append(f"|{s}|{LAB.get(k,k)}|"+"|".join(map(str,v))+"|")
    lines+=["","|种子|最终部署两组技能同局使用|都替换、仅首轮、仅后续、全部保留胜场|交互差（局）|真卡与错配卡胜场|","|---|---:|---|---:|---|"]
    for s,r in data.items():
        v=r["interaction"];cc=r["card_control"]
        lines.append(f"|{s}|{v['co_use_n']}|{v['wins_00_10_01_11']}|{v['interaction_wins']:+}|{cc['a']} 与 {cc['b']}|")
    lines+=["","交互差在同一最终权重和部署下计算，需结合实际使用次数与轨迹判断。单次错配卡对照只供诊断。若主比较不稳定，局部指标改善不足以证明持续双向协同提高整局胜率。","",
            f"上层固定请求 gpt-6.3-astra high。返回型号计数为 {dict(model_reports)}，None 表示接口未报告型号。","",
            "[逐种子、逐阶段与对照数据](paired_report.json) · [封存哈希](sealed.json) · [方法与限制](../../reviews/20261220_v15/METHOD.md)"]
    dest=OUT/"REPORT.md"
    tmp=dest.with_suffix(".tmp")
    tmp.write_text("\n".join(lines)+"\n")
    tmp.replace(dest)
    print(lines[2],flush=True)


if __name__=="__main__":
    make_report()
