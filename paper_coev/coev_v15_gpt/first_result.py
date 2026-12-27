"""Summarize dev-only comparisons. Define exposure from the initial state, before treatment."""
from pathlib import Path
from .supervise import OUT,SEEDS,read,sha,save_json,require,seed_dir,now
from .run_v15 import assert_paired,load_panel_v15
from .diagnostic import KEYS
from .live import REPORT

def initial(ep):
    m=ep["planner_telemetry"]["public_step_digest"][0]
    if not m["cell"].startswith("spread"):
        return "compact"
    return "spread_pre" if m["ph"]=="pre_contact" else "spread_immediate"


def summarize(a,b,ids):
    saved=lost=n0=n1=changed=used=0
    stages=[0,0,0]
    for i in ids:
        x,y=a["episodes"][i],b["episodes"][i]
        n0+=int(x["won"])
        n1+=int(y["won"])
        saved+=int(y["won"] and not x["won"])
        lost+=int(x["won"] and not y["won"])
        t=x["planner_telemetry"];u=y["planner_telemetry"]
        changed+=int(t["actions_sha256"]!=u["actions_sha256"])
        for j,k in enumerate(KEYS):stages[j]+=int(u["funnel"][k])-int(t["funnel"][k])
    return dict(n=len(ids),wins0=n0,wins1=n1,saved=saved,lost=lost,changed=changed,stage_deltas=stages)


def table(seed):
    d=seed_dir(seed)
    base=read(d/"k0/k0_explore_120.json")
    out=d/"diagnostic_r1"
    ts=read(d/f"decisions/demand_s{seed}_shared_first.json")["task"]
    sid=ts["skill_name"]
    if not sid.startswith("sk_"):sid="sk_"+sid
    groups={k:[i for i,e in enumerate(base["episodes"]) if k=="all" or initial(e)==k]
            for k in ["all","spread_pre","spread_immediate","compact"]}
    require(base["panel_sha256"]==load_panel_v15("dev_explore_120")["sha256"],"unexpected panel")
    res={}
    if not (out/"parent_summary.json").exists():return res
    parent=read(out/"parent.json")
    models={"parent":parent}
    if (out/"phase_a_summary.json").exists():
        p=read(out/"phase_a_summary.json")
        q=read(out/"parent_summary.json")
        require(p["program"]==q["program"],"unmatched program")
        models["phase_a"]=read(out/"phase_a.json")
    for k,z in models.items():
        assert_paired(base,z)
        before=base if k=="parent" else parent
        require(z["n"]==120 and z["panel_sha256"]==base["panel_sha256"],"incomplete dev")
        data={g:summarize(before,z,inds) for g,inds in groups.items()}
        data["fired"]=sum(int(e["planner_telemetry"]["skill_step_counts"].get(sid,0)>0) for e in z["episodes"])
        res[k]=data
    return res


def summary():
    data={s:table(s) for s in SEEDS}
    save_json(OUT/"first_result.json",dict(at=now(),by_seed=data))
    rows=["# 第一轮哪些变化来自底层学习","",
          "三个训练种子共用 120 个开发开局。每个开局按编号、环境种子及初始状态哈希配对，三组共 360 次结果，只有 120 个不同开局。下表为开发诊断，不作为盲测成绩。","",
          "三个 GPT 请求都选择在分散且尚未接敌时向团队中心集合，最多持续 16 步。每个种子预先用第一帧分成 36 个分散未接敌、24 个分散已接敌及 60 个紧凑开局。只有第一类具有调用机会。","",
          "[实验口径](METHOD.md) · [实时进度](LIVE.md) · [分组数据](../../runs/bicoskill_v15_gpt/first_result.json)",""]
    for key,desc,note in [("parent","仅改变战术部署","将新角色分派给原来的前排技能，权重与基座相同。"),
                          ("phase_a","仅改变底层技能头","沿用前一项的触发、目标、角色与队友，换入经过 56,000 步专精训练的新技能头。")]:
        rows+=["## "+desc,"",note,""]
        if not all(key in data[s] for s in SEEDS):
            rows+=["三份配对结果尚未齐全。",""]
            continue
        for group,gname in (("all","全部开局"),("spread_pre","分散且开局未接敌")):
            rows+=["### "+gname,"","|种子|之前|之后|救回|损失|动作序列有变化|齐整接敌净增|齐射就绪净增|中期指标净增|",
                   "|---|---:|---:|---:|---:|---:|---:|---:|---:|"]
            rr=[data[s][key][group] for s in SEEDS]
            totals={k:sum(r[k] for r in rr) for k in ("n","wins0","wins1","saved","lost","changed")}
            totals["stage_deltas"]=[sum(r["stage_deltas"][j] for r in rr) for j in range(3)]
            for s,v in zip(SEEDS+["合计"],rr+[totals]):
                rows+=[f"|{s}|{v['wins0']}/{v['n']}|{v['wins1']}/{v['n']}|{v['saved']}|{v['lost']}|{v['changed']}|"+"|".join(f"{q:+d}" for q in v["stage_deltas"])+"|"]
            rows+=[""]
        outside=sum(data[s][key][g]["changed"] for s in SEEDS for g in ("spread_immediate","compact"))
        rows+=[f"另外 252 次不具备开局调用机会的配对中，动作序列发生变化的有 {outside} 次。",""]
    rows+=["## 证据边界","","接敌、齐射和中期指标可以各自出现。即使第一轮观察到阶段指标改善，也需要检查后续是否提出不同需求、改变团队分工，并在独立盲测超过等预算预定课程。",""]
    tmp=REPORT/"FIRST.tmp"
    tmp.write_text("\n".join(rows))
    tmp.replace(REPORT/"FIRST.md")

if __name__=="__main__":
    summary()
