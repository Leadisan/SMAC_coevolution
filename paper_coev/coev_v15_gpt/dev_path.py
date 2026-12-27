"""Paired training and tactical changes on development data only."""
from .supervise import read,save_json,seed_dir,SEEDS,OUT,require,assert_paired
from .report import contrast
from .live import REPORT

def main():
    lines=["# 每轮收益来自权重还是重新部署","",
        "同一批 120 个确认集开局上，先保持上一轮战术换成新权重，再保持新权重换成当轮选中的战术。两次都逐局核对初始状态。差分沿实际执行顺序计算，不能当作两项互不影响的因果主效应。","",
        "|种子|轮次|上轮部署和权重|原部署配新权重|新部署配新权重|权重净胜|重规划净胜|新技能实际调用局数|",
        "|---|---|---:|---:|---:|---:|---:|---:|"]
    data={}
    totals=[]
    for s in SEEDS:
        d=seed_dir(s)
        before=read(d/"k0/k0_confirm_120.json")
        base=before
        all_rounds=[]
        for k in ["bicoskill","decoupled"]:
            r=read(d/f"arm_{k}/state.json")
            if k=="decoupled":before=base
            for i in range(1,4):
                if k=="bicoskill":
                    m=r["round_logs"][i-1]
                    mid=read(next(d.glob(f"arm_bicoskill/r{i}_*/evals/base_conf.json")))
                    rp=m["replan"]
                    sid=m["skill_id"]
                else:
                    mid=read(d/"arm_decoupled/final_eval/base_conf.json") if i==1 else before
                    rp=r["plan_logs"][i-1]
                    sid=None
                sel=rp["selected"]
                after=mid if sel=="keep_current" else read(d/"evals"/("replan_"+rp["call_name"])/(sel+"_conf.json"))
                require(after["wins"]==rp["conf_wins"],"selection drift")
                test_w=contrast(mid,before)
                test_p=contrast(after,mid)
                used=sum(int(e["planner_telemetry"]["skill_step_counts"].get(sid,0)>0) for e in after["episodes"]) if sid else None
                all_rounds.append(dict(arm=k,round=i,skill=sid,called=used,weights=test_w,replanning=test_p))
                if k=="bicoskill":
                    lines.append(f"|{s}|{i}|{before['wins']}|{mid['wins']}|{after['wins']}|{mid['wins']-before['wins']:+d}|{after['wins']-mid['wins']:+d}|{used}|")
                before=after
            require(before["wins"]==r["conf_wins"],"final drift")
        data[s]=all_rounds
    save_json(OUT/"dev_path.json",data)
    lines+=["","## 三个种子合计","",
            "|组别与轮次|开始|仅换权重|再换战术|权重净胜|重规划净胜|","|---|---:|---:|---:|---:|---:|"]
    for i in range(6):
        rr=[x[i] for x in data.values()]
        name="逐轮双向" if i<3 else "预定课程"
        a=sum(x["weights"]["b"] for x in rr)
        b=sum(x["weights"]["a"] for x in rr)
        c=sum(x["replanning"]["a"] for x in rr)
        lines.append(f"|{name} {i%3+1}|{a}|{b}|{c}|{b-a:+d}|{c-b:+d}|")
    lines+=["","预定课程从基座开始一次性计入三轮训练后的权重变化，之后三个规划轮次固定最终权重。确认集用于选部署，重规划的开发收益可能偏高。","",
            "联合训练允许修改共享主干与旧技能。即使上层保留当前部署，实际使用的旧技能也可能已经改变。若整轮退化，逐轮方法没有一条始终将上一轮完整权重与战术组合纳入竞争的路径。","",
            "[逐步救回和损失](../../runs/bicoskill_v15_gpt/dev_path.json) · [封存哈希](../../runs/bicoskill_v15_gpt/sealed.json)"]
    (REPORT/"DEV_PATH.md").write_text("\n".join(lines)+"\n")

if __name__=="__main__":main()
