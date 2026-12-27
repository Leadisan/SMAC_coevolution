"""Descriptive trajectory checks. Neither wins nor losses selected as learning targets."""
from .supervise import OUT,SEEDS,seed_dir,read,save_json,assert_paired,require
from .live import REPORT
from .first_result import initial
from .diagnostic import KEYS
from statistics import mean


def inspect(s,split):
    d=seed_dir(s)/"diagnostic_r1"
    if split=="confirm":
        d=d/"confirm"
    p,a=(read(d/(k+".json")) for k in ("parent","phase_a"))
    assert_paired(p,a)
    rows=[]
    changed_outside=0
    for old,new in zip(p["episodes"],a["episodes"]):
        t,u=old["planner_telemetry"],new["planner_telemetry"]
        before,after=t["funnel"],u["funnel"]
        require(initial(old)==initial(new),"pre-treatment stratum changed")
        if initial(old)!="spread_pre":
            changed_outside+=int(t["actions_sha256"]!=u["actions_sha256"])
            continue
        changes={}
        for k in (*KEYS,"contact_spread","first_contact_step","sync_volley_steps","cum_enemy_vit_removed"):
            changes[k]=after[k]-before[k] if None not in (after[k],before[k]) else None
        rows.append(dict(case_id=old["case_id"],ep_idx=old["ep_idx"],seed=s,panel=split,won_parent=old["won"],
                         won_phase_a=new["won"],before=before,after=after,changes=changes,
                         actions_before=t["actions_sha256"],actions_after=u["actions_sha256"]))
    lost=[r for r in rows if not r["won_parent"] and not r["won_phase_a"]]
    def shifts(key,rr):
        changes=[r["changes"][key] for r in rr if r["changes"][key] is not None]
        return dict(n=len(changes),mean=round(mean(changes),4) if changes else None,
                    net=round(sum(changes),4),added=sum(x>0 for x in changes),removed=sum(x<0 for x in changes))
    return dict(s=s,split=split,n=len(rows),n_both_lost=len(lost),changed_outside=changed_outside,
                all={k:shifts(k,rows) for k in rows[0]["changes"]},
                lost={k:shifts(k,lost) for k in KEYS},cases=rows)


def main():
    panels=[inspect(s,p) for p in ["explore","confirm"] for s in SEEDS]
    save_json(OUT/"first_mechanism.json",panels)
    r=["# 学会集合后，有没有进入此前没到过的局面","","在第一帧分散且未接敌的开局上，比较相同战术下的原前排技能和专精技能。开局状态在干预前已确定。数字为新技能减原技能，接敌时队形半径越小表示站位越集中。","",
       "|开发面板|种子|局数|接敌半径均值变化|齐整接敌净增|齐射就绪净增|中期条件净增|双方方案均输|均输局新增／失去齐整接敌|",
       "|---|---:|---:|---:|---:|---:|---:|---:|---:|"]
    for q in panels:
        a=q["all"];b=q["lost"][KEYS[0]]
        name="探索" if q["split"]=="explore" else "确认"
        r+=[f"|{name}|{q['s']}|{q['n']}|{a['contact_spread']['mean']:+.2f}|"+
            "|".join(f"{int(a[k]['net']):+d}" for k in KEYS)+f"|{q['n_both_lost']}|{b['added']}／{b['removed']}|"]
    r+=["","## 如何解读","",
        "8200 的队形半径缩小，齐整接敌净增在两批开局中分别为 11、13 局。两个方案都输的开局中也能观察到新状态。8100 和 8300 都有额外胜局，齐整接敌净增均为零。当前不能把所有胜率变化归因于集合，也不能以这些阶段指标替代整局评价。",
        "",
        "双方都输是干预后按结果选出的子集，只能展示案例。主结果应使用全部配对开局。齐射指标表示可同时开火的机会，中期条件为特定存活和损伤阈值。两者均未要求前一项已发生。",
        "",
        "## 两套部署都输、专精后才齐整接敌的确认集开局",""]
    for q in panels:
        if q["split"]=="confirm":
            for e in q["cases"]:
                if e["won_parent"] or e["won_phase_a"] or e["changes"][KEYS[0]]!=1:continue
                r += [f"- 种子 {q['s']} 的开局序号 {e['ep_idx']}，编号 `{e['case_id'][:16]}`。接敌半径 {e['before']['contact_spread']:.2f} → {e['after']['contact_spread']:.2f}。"]
    r+=["","[逐开局数据与动作摘要](../../runs/bicoskill_v15_gpt/first_mechanism.json) · [第一轮配对胜率](REPLICATION.md) · [主实验](LIVE.md)"]
    (REPORT/"MECHANISM.md").write_text("\n".join(r)+"\n")

if __name__=="__main__":
    main()
