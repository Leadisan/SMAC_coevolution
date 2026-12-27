"""Reconcile the predeclared trial, separated from every post-hoc job."""
from collections import Counter,defaultdict
from pathlib import Path
from .supervise import OUT, ORIGINAL, SEEDS,seed_dir,read,save_json,sha,counts,require,assert_paired,inputs
from .report import FULL,DEC
from .run_v15 import Exclusions,load_panel_v15
from .live import REPORT

def arm(name):
    if name.startswith("bico_") or "_bicoskill_" in name:return "full"
    if name.startswith("dec_") or "_decoupled_" in name:return "dec"
    if name.startswith("myo_") or "_myopic_" in name:return "short"
    if name.startswith("expl_"):return "fixed"
    if "_planonly_" in name:return "plan"
    if name=="geneq_580k":return "gen"
    if name=="eval_k0":return "base"
    if name.startswith("blind_"):return "test"
    if name.startswith(("probe_","batch_","positions_","pair_","first_confirm")):return "auxiliary"
    raise ValueError(name)


def audit():
    inputs()
    ex=Exclusions()
    for key in read(OUT/"protocol.json")["panels"]:
        for c in load_panel_v15(key)["cases"]:ex.add(c)
    st=(OUT/"sealed.json").stat().st_mtime
    stats=defaultdict(Counter)
    calls=Counter()
    usage=Counter()
    names=Counter()
    groups=defaultdict(Counter)
    used={}
    timestamps=[]
    for s in SEEDS:
        d=seed_dir(s)
        for j in (d/"ledgers").iterdir():
            tag=arm(j.name)
            if tag=="test":continue
            c=counts(j)
            require(not c["test_eval"],"test leakage in development log")
            stats[tag].update(c)
        stats["base"].update(counts(seed_dir(s,ORIGINAL)/"ledgers/build_k0"))
        for k in (d/"calls").glob("*/accepted.json"):
            z=read(k)
            require(z["model_requested"]=="gpt-6.3-astra" and z["effort"]=="high","bad LLM record")
            require(k.stat().st_mtime<st,"after-seal answer")
            names[str(z["model_reported"])]+=1
            lab=k.parent.name
            if lab.endswith("shared_first"):kind="shared"
            elif lab.endswith("_cards"):kind="posthoc_cards"
            elif "_bicoskill_" in lab:kind="full"
            elif "_decoupled_" in lab:kind="dec"
            elif "_myopic_" in lab:kind="short"
            elif "_planonly_" in lab:kind="plan"
            else:raise ValueError(lab)
            calls[kind]+=1
            usage[(kind,"input")]+=z["usage"]["input_tokens"]
            usage[(kind,"output")]+=z["usage"]["output_tokens"]
            usage[(kind,"attempts")]+=len(list(k.parent.glob("attempt_*")))
        for k in (d/"calls").glob("*/attempt_*/request.json"):
            require(k.stat().st_mtime<st,"after-seal call")
        a,b=[read(d/"blind/blind_in_dist_300"/(key+".json")) for key in (FULL,DEC)]
        assert_paired(a,b)
        for e,f in zip(a["episodes"],b["episodes"]):
            x=e["planner_telemetry"]["opening_cell"]
            require(x==f["planner_telemetry"]["opening_cell"],"opening changed")
            groups[x].update(n=1,full=int(e["won"]),dec=int(f["won"]),saved=int(e["won"] and not f["won"]),lost=int(f["won"] and not e["won"]))
        for k,m in zip(("bicoskill","decoupled"),(a,b)):
            slots=read(d/("arm_"+k)/"state.json")["skill_to_slot"]
            skills=sorted(slots,key=slots.get)[3:]
            used[f"{s}_{k}"]={sid:sum(int(e["planner_telemetry"]["skill_step_counts"].get(sid,0)>0) for e in m["episodes"]) for sid in skills}
    require(stats["base"]["demo"]==60000 and stats["base"]["skill_train"]==480000,"base mismatch")
    require(all(stats[k]["skill_train"]==1260000 for k in ("full","dec","short","fixed")),"specialist steps")
    require(stats["gen"]["combat"]==1740000,"unconditional")
    require(calls==Counter(full=15,dec=15,shared=3,plan=9,short=18,posthoc_cards=6),"LLM calls")
    save_json(OUT/"expense_and_cells.json",dict(history=stats,calls=calls,usage={str(k):v for k,v in usage.items()},
                reported=names,groups=groups,used=used,distinct=[len(ex.ids),len(ex.configs),len(ex.seeds)]))
    text=["# 配对、预算与执行检查","",
          f"七张面板共 {len(ex.ids)} 个不同开局编号，{len(ex.configs)} 套双方实际阵容与坐标，{len(ex.seeds)} 个不同的游戏随机种子。三组训练复用各自相同的评估开局。","",
          "## 自然分布主比较按初始场景拆分","",
          "|初始场景|局数|逐轮组胜场|预定组胜场|救回|损失|净增|","|---|---:|---:|---:|---:|---:|---:|"]
    for cell,label in [("compact_balanced","紧凑均衡"),("compact_melee","紧凑近战偏多"),("spread_balanced","分散均衡"),("spread_melee","分散近战偏多")]:
        row=groups[cell]
        text.append(f"|{label}|{row['n']}|{row['full']}|{row['dec']}|{row['saved']}|{row['lost']}|{row['full']-row['dec']:+d}|")
    text+=["","## 自然分布下逐轮新技能的实际调用局数","","每格分母 300。一次对局可能同时调用多项技能。","",
           "|种子|方法|第一项|第二项|第三项|","|---|---|---:|---:|---:|"]
    for key,rec in used.items():
        s,k=key.split("_")
        name="逐轮" if k=="bicoskill" else "预定"
        text.append(f"|{s}|{name}|"+'|'.join(str(x) for x in rec.values())+'|')
    text+=["","## 训练与选择成本","",
           "第一列按同一训练种子内各方法可用的全部训练步计费，共享基座只实际构建一次。开发评估步为三个种子合计，不包括共享基座评估和任何附加诊断。模型调用数包含接受的任务与重规划，不含后续独立真卡和错配卡诊断。两组分别计入同一份第一轮需求。","",
           "|方法|每种子训练步|开发评估步合计|有效上层决策合计|实际请求含重试及共用|","|---|---:|---:|---:|---:|"]
    for k,label in [("full","逐轮双向"),("dec","预定课程"),("short","短视筛选"),("fixed","固定课程"),("gen","单策略 PPO"),("plan","仅规划")]:
        shared=k in ("full","dec")
        text.append(f"|{label}|{180000 if k=='plan' else 600000:,}|{stats[k]['dev_eval']:,}|{calls[k]+int(shared)*3}|{usage[(k,'attempts')]+int(shared)*usage[('shared','attempts')]}|")
    text+=["",f"共享基座评估另有 {stats['base']['dev_eval']:,} 步。全部 {sum(calls.values())} 份正式上层回执均在封存之前，包含独立的 6 份真卡和错配卡诊断。请求为 gpt-6.3-astra，high。返回型号计数为 {dict(names)}，None 表示接口没有返回型号。","",
           "原始基座脚本首次运行中断的评估、分批调度一致性复核、独立的早期诊断、替换对照和奖励复训均单列，不参与主策略选择。开发评估与重试开销不同，只有环境训练预算和两组有效规划次数匹配。","",
           "[预算与调用明细](../../runs/bicoskill_v15_gpt/expense_and_cells.json) · [主比较](PRIMARY.md)"]
    (REPORT/"AUDIT.md").write_text("\n".join(text)+"\n")

if __name__=="__main__":audit()
