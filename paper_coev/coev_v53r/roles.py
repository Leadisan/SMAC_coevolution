"""Correct the old attribution from archived plans and complete telemetry, without rerunning V5.1."""
from .audit import P,REV,read,check,save_json,assert_paired,compare
from paper_coev.coev_v51.stage3_downward_fork import render_stage3_report, role_assignments


def main():
    s3 = P.parent/"bicoskill_v51_stage3_s1330"
    summary = read(s3/"stage3_summary.json")
    s2 = P.parent/summary["stage2_run"]
    roles = role_assignments(read(s2/"plans_2C.json")["plans"])
    base = read(s2/"evals/s__base_none.json")
    for plan in ("old","new"):
        check(roles[plan]["source"]=="diagnostic_probe","unexpected upstream choice")
        check(roles[plan]["evaluated"]==summary["P_"+plan],"changed intervention")
        for skills in ("old","new"):
            d=read(s2/f"evals/s__P_{plan}__on__K_{skills}.json")
            assert_paired(d,base)
            for a,b in zip(d["episodes"],base["episodes"]):
                t=a["planner_telemetry"]
                check(t["planned_mode"]=="none" and t["peel_steps_total"]==0,"unexpected activation")
                check(t["actions_sha256"]==b["planner_telemetry"]["actions_sha256"] and a["won"]==b["won"],"policy")
    ref = read(s3/"evals/pnew__base_none.json")
    stats = {}
    for file in sorted((s3/"evals").glob("p*__*.json")):
        key,branch = file.stem.split("__")
        rows = read(file)
        assert_paired(rows,ref)
        modes=set(e["planner_telemetry"]["planned_mode"] for e in rows["episodes"])
        expected=set(roles[key[1:]]["evaluated"].values()) if branch!="base_none" else {"none"}
        check(modes==expected,"plan mismatch")
        y=[int(e["won"]) for e in rows["episodes"]]
        check(sum(y)==summary["eval_under_P_"+key[1:]][branch]["wins"],"summary mismatch")
        stats[file.stem]=dict(wins=sum(y),vs_disabled=compare(y,ref["outcomes"]),
            active=sum(e["planner_telemetry"]["peel_steps_total"]>0 for e in rows["episodes"]))
        summary["eval_under_P_"+key[1:]][branch]["executed_episodes"]=stats[file.stem]["active"]
    save_json(REV/"role_audit.json",dict(role_assignments=roles,stage2_identical_to_disabled=base["wins"],stage3=stats))
    text=render_stage3_report(dict(summary,role_assignments=roles))
    text+="\n## 归因更正\n\n第二阶段四种组合与关闭技能的全部 120 局动作哈希逐局相同。第三阶段的原始提示将诊断分工写作已更新的上层计划，同时附带的决策数据仍为全关。这里保留旧训练结果，只修正其归因。满足触发条件与实际执行技能分开统计，关闭组实际执行次数为零。\n"
    (REV/"V51_STAGE3_CORRECTED.md").write_text(text)
    print("Stage 2",base["wins"],"Stage 3",stats["pnew__llm_revised_contract"],stats["pnew__base_none"])


if __name__=="__main__":
    main()
