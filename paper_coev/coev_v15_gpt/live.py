"""Refresh the local progress report without opening any blind game file."""
from collections import Counter
from pathlib import Path
from datetime import datetime
import json, time, sys

REPO=Path(__file__).resolve().parents[2]
D=REPO/"paper_coev/runs/bicoskill_v15_gpt"
F=D.with_name("bicoskill_v15")
REPORT=REPO/"paper_coev/reviews/20261220_v15"
S=[8100,8200,8300]
ARM={"bicoskill":"逐轮双向","decoupled":"预定课程","myopic":"短视筛选","planonly":"仅规划","explonly":"固定课程","geneq":"单策略 PPO"}
PFX={"bicoskill":"bico","decoupled":"dec","myopic":"myo","explonly":"expl"}
STATUS={"running":"进行中","waiting":"等待","failed":"需排查","complete":"已退出"}


def get(p):
    return json.loads(p.read_text()) if p.exists() else {}


def wins(x,n=120):
    if x is None:return "—"
    return f"{x}/{n} ({100*x/n:.1f}%)"


def steps(d):
    return sum(p.read_bytes().count(b" ok\n") for p in d.glob("worker_*.steps"))


def diff(row):
    r=row.get("measured")
    if not r:return "待完成"
    return f"{r['wins_before']} → {r['wins_after']}，救回 {r['saved']}，损失 {r['broken']}，触发 {r['executed_n']} 局"


def render():
    t=datetime.now().astimezone()
    hb=get(D/"heartbeat.json")
    ts=hb.get("at")
    phase="盲测" if hb.get("phase")=="blind" else "训练与开发验证"
    complete=(D/"REPORT.md").exists()
    if complete:
        phase="已完成，全部训练和盲测任务均已退出"
    delay=(t-datetime.fromisoformat(ts)).total_seconds() if ts and not complete else 0
    rows=[
        "# BiCoSkill V15-G 实时记录","",
        f"更新于 {t.strftime('%Y-%m-%d %H:%M:%S %Z')}。当前阶段为{phase}。最近一次调度心跳为 {ts}。",
        "",
        "主比较为逐轮双向与预定课程在同一批 300 个未参与规划的神族 5v5 开局上的胜率差。每个种子内逐局配对，三个训练种子等权。纯规划只用 18 万步，其他各组 60 万步均含 2 万步示范。",
        "",
        f"[协议]({D}/protocol.json) · [训练设计哈希]({D}/design.json) · [调度日志]({D}/logs/supervise.log) · [审查方法]({REPORT}/METHOD.md)",""]
    if delay>120:rows+=["**调度心跳超过两分钟，请对照退出日志。**",""]
    if (D/"REPORT.md").exists():rows += [f"[完整盲测结果]({D}/REPORT.md)",""]
    failed=[j for j,v in hb.get("jobs",{}).items() if v=="failed"]
    if failed: rows+=["**待排查** "+", ".join(failed),""]
    rows+=["## 共享基座","", "|训练种子|已记录训练步|探索集|确认集|开发评估步|","|---|---:|---:|---:|---:|"]
    for s in S:
        k=F/f"seed_{s}"
        r=get(D/f"seed_{s}/k0/state.json")
        rows+=[f"|[{s}]({F}/logs/build_k0_s{s}.log)|{steps(k/'ledgers/build_k0'):,} / 180,000|{wins(r.get('k0_exp_wins'))}|{wins(r.get('k0_conf_wins'))}|{steps(D/f'seed_{s}'/'ledgers/eval_k0'):,}|"]
    rows+=["","## 六组进度","", "步数包括共享示范或共享基座。各轮确认集参与选版，以下胜场只描述开发进展。盲测单独封存。","",
           "|方法|8100|8200|8300|","|---|---|---|---|"]
    for a,label in ARM.items():
        cells=[]
        for s in S:
            d=D/f"seed_{s}"; ld=d/"ledgers"
            st=get(d/f"arm_{a}/state.json")
            status=hb.get("jobs",{}).get(f"arm_{a}_{s}","waiting")
            name=STATUS[status]
            if st:
                name="完成" if not st.get("conf_wins") and "conf_wins" not in st else wins(st.get("conf_wins"))
            elif a=="bicoskill":
                for r in sorted(d.glob("arm_bicoskill/r*_*/round_complete.json")):
                    x=get(r)["log"]
                    name=f"R{x['round']} "+wins(x["active_conf_wins"])
            if a=="geneq": n=20000+steps(ld/"geneq_580k")
            else:
                n=180000 if (d/"k0/state.json").exists() else 0
                if a in PFX:n+=sum(steps(ld/f"{PFX[a]}_r{i}") for i in (1,2,3))
            log=D/f"logs/arm_{a}_s{s}.log"
            tag=f"{name} · {n:,} 步"
            cells.append(f"[{tag}]({log})" if log.exists() else tag)
        rows.append("|"+label+"|"+"|".join(cells)+"|")
    rows+=["","## 第一轮的独立配对诊断","",
           "每行使用同一组 120 个开发开局。中列只改变部署，由原权重执行新角色。右列固定战术、目标和队友，用经过 5.6 万步专精训练的新技能头替换原技能头。两列都不用于选版。","",
           "|种子|基座部署 → 新部署下的原技能|原技能 → 新技能|","|---|---|---|"]
    for s in S:
        d=D/f"seed_{s}/diagnostic_r1"
        rows+=[f"|{s}|{diff(get(d/'parent_summary.json'))}|{diff(get(d/'phase_a_summary.json'))}|"]
    rows+=["","## 上层需求与实际部署","",
           "上层按 gpt-6.3-astra、high 发起请求。原始输入、回答和调用元数据分别存档。预检估计只说明规则条件可能满足。",""]
    for s in S:
        d=D/f"seed_{s}"
        for i in [1,2,3]:
            name=f"demand_s{s}_"+("shared_first" if i==1 else f"bicoskill_r{i}")
            dec=get(d/f"decisions/{name}.json")
            if not dec:continue
            f=d/"calls"/name
            r=get(f/"accepted.json")
            task=dec["task"]; sid=task["skill_name"]
            if not sid.startswith("sk_"):sid="sk_"+sid
            folder=d/f"arm_bicoskill/r{i}_{sid}"
            tr=get(folder/"phase_a_specialist/train_receipt.json")
            comp=get(folder/"round_complete.json")
            rows += [f"### 种子 {s} 第 {i} 轮 · `{sid}`","",
                     f"[输入]({f}/{r['attempt']}/prompt.txt) · [原始回答]({f}/accepted.json) · [可执行任务]({d}/decisions/{name}.json)","",
                     f"技能类型为 `{task['behavior_archetype']}`，训练对象为 `{task['target_group']}`，搭档为 `{task['partner_skill_id']}`。", "",
                     task["bottleneck_hypothesis"].replace("\n"," "),"",task["expected_funnel_unlock"].replace("\n"," "),""]
            if tr:
                rows+=[f"专精训练中有 {tr['trainable_agent_steps']:,} 个可训练智能体步，记录 {tr['actor_updates']} 次策略更新，冻结参数最大漂移为 {tr['max_frozen_drift']}。",""]
            if comp:
                c=comp["log"]; rp=c["replan"]
                rows+=[f"实际选择 {rp['selected']}，新技能状态为 {c['archive_status']}，确认集 {wins(c['active_conf_wins'])}。[评估记录]({folder}/round_complete.json)",""]
    if phase=="盲测" and not complete:
        rows+=["## 盲测进度","",str(dict(Counter(hb["jobs"].values()))),"","完成后自动复核逐局初始状态及实际预算。"]
    REPORT.mkdir(exist_ok=True,parents=True)
    p=REPORT/"LIVE.md"
    temp=p.with_suffix(".tmp")
    temp.write_text("\n".join(rows)+"\n")
    temp.replace(p)


if __name__=="__main__":
    while True:
        render()
        if "--watch" not in sys.argv or (D/"REPORT.md").exists():
            break
        time.sleep(45)
