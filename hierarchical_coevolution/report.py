"""Generate a verified Chinese pilot report; neither runs games nor calls LLMs."""
from __future__ import annotations

import argparse
from collections import Counter
import hashlib
import json
import os
from pathlib import Path
import sys

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from hierarchical_coevolution.audit import AuditError, load_run, read, require, sha


AUDITS = {
    "smoke_identity.json": {"plain": "smoke/plain", "A": "smoke/A"},
    "smoke_audit.json": {"A": "smoke/A", "B": "smoke/B"},
    "development_audit.json": {"A": "development/A", "B": "development/B"},
    "confirmation_audit.json": {"A": "confirmation/A", "B": "confirmation/B", "C": "confirmation/C"},
}
CHOICE_NAMES = {"adaptive_balanced": "自适应交战（均衡）", "adaptive_aggressive": "自适应交战（进攻）",
                "adaptive_defensive": "自适应交战（防御）", "focus_fire": "预算集火", "cover_retreat": "掩护撤退"}
FEATURE_NAMES = {"alive_fraction": "友方存活比例", "mean_ally_hp": "友方平均生命/护盾比例",
                 "min_ally_hp": "友方最低生命/护盾比例", "low_ally_fraction": "低血量友军比例",
                 "available_attack_fraction": "有合法攻击动作的友军比例", "visible_enemy_count": "可见敌人数",
                 "visible_hp_ratio": "友方与可见敌方有效生命比", "ready_fraction": "武器就绪友军比例"}
OPERATORS = {"lt": "<", "le": "≤", "gt": ">", "ge": "≥"}


def llm_digest(value):
    text = json.dumps(value, ensure_ascii=False, sort_keys=True, separators=(",", ":"), allow_nan=False)
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def within(path, parent):
    try:
        Path(path).resolve().relative_to(Path(parent).resolve())
        return True
    except ValueError:
        return False


def verify_audit(study, filename, expected):
    path = study / filename
    data = read(path)
    require(data.get("status") == "complete" and not data.get("errors"), "审计未通过：" + filename)
    require(set(data.get("runs", {})) == set(expected), "审计分组不匹配：" + filename)
    protocol_hash = sha(study / "protocol.json")
    protocol = read(study / "protocol.json")
    for label, relative in expected.items():
        row = data["runs"][label]
        directory = (study / relative).resolve()
        require(Path(row["path"]).resolve() == directory, "审计运行路径不匹配：" + relative)
        require(row["status"] == "complete" and row["protocol_sha256"] == protocol_hash, "审计协议不匹配：" + relative)
        require(row["execution_source_hashes"] == protocol["execution_source_hashes"], "审计源码身份不匹配：" + relative)
        expected_files = {"run.json", "summary.json", "manifest.json", "episodes.json", "events.jsonl"}
        require(set(row["artifact_sha256"]) == expected_files, "审计产物清单不完整：" + relative)
        for name, expected_hash in row["artifact_sha256"].items():
            require(sha(directory / name) == expected_hash, "审计后原始产物发生变化：" + relative + "/" + name)
        manifest = read(directory / "manifest.json")
        require(row["manifest_sha256"] == protocol["splits"][row["split"]]["sha256"] == manifest["sha256"], "清单哈希不匹配")
        require(row["games"] == protocol["splits"][row["split"]]["count"], "审计回合数不匹配")
        replays = list((directory / "replays").glob("*.SC2Replay"))
        require(len(replays) == row["games"] and all(r.stat().st_size > 0 for r in replays), "回放丢失或为空：" + relative)
    comparisons = data.get("comparisons", {})
    require(len(comparisons) == len(expected) * (len(expected) - 1) // 2, "配对比较不完整：" + filename)
    require(all(c.get("status") == "complete" for c in comparisons.values()), "配对比较未通过")
    if filename == "smoke_identity.json":
        require(comparisons and all(c.get("identity_requested") and c.get("identity_passed") for c in comparisons.values()), "plain/A 行为一致性未通过")
    return data


def verify_llm_results(study):
    attempts, unfinished = [], []
    usage = Counter()
    directories = sorted(p for p in (study / "llm").glob("*") if p.is_dir())
    for directory in directories:
        result_path = directory / "result.json"
        if not result_path.exists():
            unfinished.append("LLM 请求未完成：" + directory.name)
            continue
        data = read(result_path)
        require(data.get("status") in ("complete", "failed"), "无效 LLM 结果状态")
        require(data.get("provider_requests") in (0, 1), "无效 provider 请求计数")
        require(data.get("parameter_training") is False and data.get("tools_allowed") is False, "LLM 调用模式不符合协议")
        require(sha(directory / "prompt.txt") == data["prompt_sha256"], "LLM prompt 哈希不匹配")
        require(llm_digest(read(directory / "input.json")) == data["input_sha256"], "LLM 输入哈希不匹配")
        require(llm_digest(read(directory / "schema.json")) == data["schema_sha256"], "LLM schema 哈希不匹配")
        if data["status"] == "complete":
            require(llm_digest(read(directory / "response.json")) == data["response_sha256"], "LLM 响应哈希不匹配")
        values = data.get("usage", {})
        require(isinstance(values, dict) and all(type(v) is int and v >= 0 for v in values.values()), "无效 token 统计")
        usage.update(values)
        attempts.append({"directory": str(directory), "name": directory.name, "status": data["status"],
                         "kind": data["kind"], "provider_requests": data["provider_requests"],
                         "model": data["model"], "effort": data["effort"], "usage": values,
                         "latency_seconds": data.get("latency_seconds"), "error": data.get("error"),
                         "result_sha256": sha(result_path),
                         "response_sha256": data.get("response_sha256")})
    return {"attempts": attempts, "unfinished": unfinished, "attempt_directories": len(directories),
            "recorded_provider_requests": sum(a["provider_requests"] for a in attempts),
            "successful_requests": sum(a["status"] == "complete" for a in attempts),
            "failed_requests": sum(a["status"] == "failed" for a in attempts), "usage": dict(usage),
            "input_plus_output_tokens": usage.get("input_tokens", 0) + usage.get("output_tokens", 0),
            "token_note": "按 provider 字段累计；cached_input_tokens 与 reasoning_output_tokens 单列，不重复加总。失败请求若未返回 usage，其 token 成本未知。",
            "failed_requests_without_usage": sum(a["status"] == "failed" and not a["usage"] for a in attempts)}


def verify_frozen_response(study, relative, kind):
    path = study / relative
    freeze_path = path.with_name(path.stem + "_freeze.json")
    value, frozen = read(path), read(freeze_path)
    require(sha(path) == frozen["sha256"], "冻结响应哈希不匹配：" + relative)
    require(frozen["protocol_sha256"] == sha(study / "protocol.json"), "响应冻结协议不匹配")
    require(frozen.get("source") == "actual_llm_response" and frozen.get("confirmation_accessed") is False,
            "响应来源或测试隔离不匹配")
    result_path = Path(frozen["llm_result"]).resolve()
    require(within(result_path, study / "llm") and result_path.name == "result.json", "LLM 结果来源不属于当前研究")
    result = read(result_path)
    require(result["status"] == "complete" and result["kind"] == kind, "所需 LLM 请求未成功")
    require(llm_digest(value) == result["response_sha256"], "落地计划并非已记录的原始模型响应")
    require(value == read(result_path.parent / "response.json"), "落地计划与 provider 响应不同")
    inputs = read(result_path.parent / "input.json")
    if kind != "skill_plan":
        feedback = inputs["feedback"]
        require(feedback.get("split") == "development_only" and feedback.get("confirmation_outcomes_accessed") is False,
                "修订反馈并非开发集隔离数据")
    if kind == "exploration_task":
        require(value.get("implementation_status") == "proposal_only", "探索任务不能声称已实现")
    return {"path": str(path), "sha256": sha(path), "freeze_sha256": sha(freeze_path),
            "llm_result": str(result_path), "value": value}


def prepilot_cost(study):
    previous = study.parent / "coevolution_start_v1_20261116"
    path = previous / "smoke/plain"
    if not path.exists():
        return {"path": str(previous), "status": "not_found", "games": 0, "environment_steps": 0, "replays": 0}
    audited = load_run(path)["audit"]
    attempts = list((previous / "llm").glob("*/result.json"))
    recorded_requests = sum(read(p).get("provider_requests", 0) for p in attempts)
    return {"path": str(previous), "status": "separately_audited_cost_only",
            **{k: audited[k] for k in ("games", "environment_steps", "replays")},
            "recorded_provider_requests": recorded_requests, "artifact_sha256": audited["artifact_sha256"],
            "note": "v1 预跑保留；提交前 JSON 输入类型校验问题随后修复并另立 v2。该成本不并入 v2 的胜率与独立场景数。"}


def build_status(study, *, partial=False):
    study = Path(study).resolve()
    protocol = read(study / "protocol.json")
    problems, audits, unique_runs = [], {}, {}
    require(protocol.get("lower_executors_trained") is False and protocol.get("llm_parameters_trained") is False,
            "本报告只适用于冻结规则库的上层反馈阶段")
    for filename, expected in AUDITS.items():
        try:
            data = verify_audit(study, filename, expected)
            audits[filename] = data
            for label, relative in expected.items():
                unique_runs[relative] = data["runs"][label]
        except (OSError, AuditError, KeyError, TypeError, ValueError) as error:
            problems.append({"item": filename, "error": str(error)})
    llm = {"attempts": [], "usage": {}, "recorded_provider_requests": 0,
           "successful_requests": 0, "failed_requests": 0, "input_plus_output_tokens": 0}
    try:
        llm = verify_llm_results(study)
        problems.extend({"item": "llm", "error": text} for text in llm["unfinished"])
        require(llm["attempt_directories"] <= protocol["maximum_llm_requests_including_retries"], "LLM 请求预算超出")
        require(llm["successful_requests"] >= protocol["expected_successful_llm_requests"], "三项所需 LLM 调用尚未全部成功")
        require(all(a["model"] == protocol["llm_model"] and a["effort"] == protocol["llm_effort"] for a in llm["attempts"]), "LLM 模型或推理配置变化")
    except (OSError, AuditError, KeyError, TypeError, ValueError) as error:
        problems.append({"item": "llm", "error": str(error)})
    responses = {}
    for label, relative, kind in (("initial", "plans/initial.json", "skill_plan"),
                                  ("revised", "plans/revised.json", "feedback_revision"),
                                  ("exploration", "exploration_task.json", "exploration_task")):
        try:
            responses[label] = verify_frozen_response(study, relative, kind)
        except (OSError, AuditError, KeyError, TypeError, ValueError) as error:
            problems.append({"item": relative, "error": str(error)})
    expected_runs = {f"{split}/{arm}" for split, arms in protocol["schedule"].items() for arm in arms}
    require(set(unique_runs) <= expected_runs, "出现未声明的运行组")
    missing_runs = sorted(expected_runs - set(unique_runs))
    if missing_runs:
        problems.append({"item": "formal_runs", "error": "未通过完整审计的运行组：" + ", ".join(missing_runs)})
    totals = {name: sum(row[name] for row in unique_runs.values()) for name in ("games", "environment_steps", "replays")}
    if totals["games"] != protocol["maximum_games"]:
        problems.append({"item": "formal_budget", "error": f"通过审计 {totals['games']}/{protocol['maximum_games']} 局"})
    # A result cannot be detached from the candidate that actually generated it.
    for relative, row in unique_runs.items():
        expected = responses.get("initial" if row["arm"] == "B" else "revised") if row["arm"] in ("B", "C") else None
        if row["arm"] in ("B", "C") and expected and row["plan_sha256"] != expected["sha256"]:
            problems.append({"item": relative, "error": "运行使用的计划与冻结计划不一致"})
    try:
        prior = prepilot_cost(study)
    except (OSError, AuditError, KeyError, TypeError, ValueError) as error:
        prior = {"status": "unverified", "error": str(error)}
        problems.append({"item": "prepilot_cost", "error": str(error)})
    if problems and not partial:
        raise AuditError("报告条件未满足；如需明确的未完成报告请使用 --partial：" + json.dumps(problems, ensure_ascii=False))
    input_ambiguities = []
    for path in sorted((study / "llm").glob("*/input.json")):
        inputs = read(path)
        if inputs.get("public_environment", {}).get("skills") == "off" and inputs.get("choices"):
            input_ambiguities.append({"input_path": str(path), "legacy_field": "public_environment.skills=off",
                                      "explicit_skill_choices_present": True,
                                      "decision_contract_present": bool(inputs.get("decision_contract"))})
    suggested = responses.get("exploration", {}).get("value", {}).get("suggested_change", "").lower()
    proposal_scope = "upper_rule_order_only" if "rule-order" in suggested and "existing executors" in suggested else "unclassified_proposal_only"
    gpu_path = study / "host_gpu_probe.json"
    gpu_probe = {"path": str(gpu_path), "sha256": sha(gpu_path), "value": read(gpu_path)} if gpu_path.exists() else None
    return {"schema_version": 1, "status": "partial" if problems else "complete",
            "study": str(study), "date": protocol["date"], "protocol_sha256": sha(study / "protocol.json"),
            "report_source_sha256": sha(__file__), "formal_totals": totals,
            "formal_expected_games": protocol["maximum_games"],
            "planned_unique_scenarios": sum(v["count"] for v in protocol["splits"].values()),
            "verified_unique_scenarios": len({e["scenario_sha256"] for row in unique_runs.values() for e in row["episodes"]}),
            "runs": unique_runs, "audit_sha256": {n: sha(study / n) for n in audits},
            "comparisons": {name: data["comparisons"] for name, data in audits.items()},
            "llm": llm, "responses": responses, "prepilot_cost": prior, "unfinished_or_invalid": problems,
            "known_input_ambiguities": input_ambiguities,
            "proposal_scope": proposal_scope, "lower_training_task_ready": False,
            "host_gpu_probe": gpu_probe,
            "missing_lower_training_contract": ["structured_roles", "measurable_goal", "termination_conditions", "implemented_auxiliary_rewards", "primitive_action_exploration"],
            "lower_executors_trained": False, "llm_parameters_trained": False,
            "new_skill_checkpoint_created": False, "default_policy_replaced": False,
            "research_stage": "fixed_library_compiled_upper_feedback",
            "primary_comparison": "confirmation C minus A", "secondary_comparisons": ["confirmation B minus A", "confirmation C minus B"],
            "interpretation": "本阶段检验固定规则技能库上的 LLM 条件计划与开发反馈修订；不证明底层技能发现、模型微调或跨地图优势。"}


def percentage(value):
    return f"{100 * value:.2f}%"


def interval(value):
    return f"[{100 * value[0]:+.2f}, {100 * value[1]:+.2f}]"


def markdown_link(title, target, output):
    relative = os.path.relpath(str(target), str(output.parent))
    return f"[{title}](<{relative}>)"


def markdown(status, output):
    study = Path(status["study"])
    totals, llm = status["formal_totals"], status["llm"]
    lines = ["# SMAC 上下层协同探索：固定技能库上层反馈首轮报告", "",
             f"日期：{status['date']}。报告状态：**{'完整' if status['status'] == 'complete' else '未完成（显式 partial）'}**。", "",
             f"正式研究经完整审计的运行共 **{totals['games']}/{status['formal_expected_games']} 局**、**{totals['environment_steps']} 个环境步**及 **{totals['replays']} 份回放**。预定包含 {status['planned_unique_scenarios']} 个新随机场景，其中已审计 {status['verified_unique_scenarios']} 个；场景在不同分支重跑不算新的独立样本。", "",
             "本轮固定现有规则技能，先由 LLM 生成条件选择计划 B，再根据开发集反馈修订为 C。真实对局中执行的是编译后的条件计划，没有逐步在线 LLM 推理。**未训练底层神经策略、未微调 LLM 参数、未新增技能 checkpoint，也未替换默认策略。**", "",
             "A 为规则基线，B 为初版 LLM 计划，C 为仅使用开发反馈修订的计划；plain 为未加调度包装的规则路径，仅用于 smoke 一致性验收。", "",
             "## 完成情况与对战结果", "",
             "| 阶段/组别 | 完成局数 | 胜局 | 胜率 | Wilson 95% 区间 | 环境步 |", "|---|---:|---:|---:|---|---:|"]
    for relative in ("smoke/plain", "smoke/A", "smoke/B", "development/A", "development/B", "confirmation/A", "confirmation/B", "confirmation/C"):
        row = status["runs"].get(relative)
        if row:
            lo, hi = row["win_rate_wilson_95"]
            lines.append(f"| {relative} | {row['games']} | {row['outcomes']['win']} | {percentage(row['win_rate'])} | [{percentage(lo)}, {percentage(hi)}] | {row['environment_steps']} |")
        else:
            lines.append(f"| {relative} | 未完成或未通过审计 | — | — | — | — |")
    lines += ["", "## 配对收益", "",
              "确认集主比较为 C−A，B−A 与 C−B 为次要比较。开发集仅用于形成修订，不能与确认集混算为独立确认。", "",
              "| 阶段 | 比较（后者−前者） | 配对场景 | 新增胜局 | 退化胜局 | 胜率差（百分点） | 保守精确 95% 区间（百分点） | 双侧精确 McNemar p |", "|---|---|---:|---:|---:|---:|---|---:|"]
    for name, stage in (("development_audit.json", "开发"), ("confirmation_audit.json", "确认")):
        for key, comparison in status["comparisons"].get(name, {}).items():
            left, right = key.split("__vs__")
            mark = "（主比较）" if stage == "确认" and (left, right) == ("A", "C") else ""
            lines.append(f"| {stage} | {right}−{left}{mark} | {comparison['n_pairs']} | {comparison['gained_wins']} | {comparison['lost_wins']} | {comparison['paired_win_difference'] * 100:+.2f} | {interval(comparison['paired_difference_conservative_exact_95'])} | {comparison['exact_mcnemar_two_sided_p']:.4g} |")
    lines += ["", "区间使用新增/退化胜率的两个 97.5% Clopper–Pearson 区间，经 Bonferroni 合并得到保守的配对差区间。没有胜负翻转也不等于证明两种方法等价；小样本点估计不构成普遍优越性结论。", "",
              "本轮只比较少量受限的条件选择计划，未穷尽已有技能的组合空间。即使未观察到提升，也不能据此认定技能库已经达到上限或证明必须增加新技能；后续需要更有竞争力的组合对照和完整的底层探索任务。", "",
              "## 计划与实际调用", ""]
    for label, title in (("initial", "B：初版计划"), ("revised", "C：开发反馈修订计划")):
        record = status["responses"].get(label)
        lines.append(f"**{title}**")
        lines.append("")
        if not record:
            lines += ["尚未取得可核验的冻结响应。", ""]
            continue
        plan = record["value"]
        lines.append("按列示顺序匹配第一条成立的规则：")
        lines.append("")
        for index, rule in enumerate(plan["rules"], 1):
            conditions = " 且 ".join(f"{FEATURE_NAMES.get(c['feature'], c['feature'])} {OPERATORS[c['op']]} {c['threshold']:g}" for c in rule["all"])
            lines.append(f"{index}. {conditions} → {CHOICE_NAMES.get(rule['choice'], rule['choice'])}。")
        lines += ["", "否则使用：" + CHOICE_NAMES.get(plan["default_choice"], plan["default_choice"]) + "。", "",
                  markdown_link("原始计划与战术假设", record["path"], output) + "；该假设由 LLM 提出，是否有效以对战结果为准。", ""]
    lines += ["| 运行组 | 实际决策边界 | 边界技能次数 | 拒绝命令 |", "|---|---:|---|---:|"]
    for relative, row in status["runs"].items():
        counts = "; ".join(f"{name}: {count}" for name, count in sorted(row["boundary_skill_counts"].items())) or "—"
        lines.append(f"| {relative} | {row['decision_boundaries']} | {counts} | {row['rejected_commands']} |")
    lines += ["", "实际技能选择以 `skill_step.coevolution` 和 `skill_step.skill` 为准；原 `skill_started` 记录的是运行器默认请求。选择改变、实际动作改变及终局胜负改变是不同证据。", "",
              "## LLM 请求与成本", "",
              f"已记录 provider 请求 **{llm['recorded_provider_requests']} 次**，成功 **{llm['successful_requests']} 次**，失败 **{llm['failed_requests']} 次**。", "",
              "| 请求 | 用途 | 状态 | 输入 token | 输出 token | 缓存输入 token | 推理输出 token |", "|---|---|---|---:|---:|---:|---:|"]
    for attempt in llm["attempts"]:
        usage = attempt["usage"]
        values = [str(usage.get(k, "未知")) for k in ("input_tokens", "output_tokens", "cached_input_tokens", "reasoning_output_tokens")]
        lines.append(f"| {attempt['name']} | {attempt['kind']} | {attempt['status']} | " + " | ".join(values) + " |")
    lines += ["", f"按已返回 usage 统计，输入加输出合计 **{llm['input_plus_output_tokens']} token**。缓存输入和推理输出按 provider 字段单列，不再重复加到总数；未返回 usage 的失败请求成本未知。未假定服务单价。", ""]
    prior = status["prepilot_cost"]
    if prior.get("status") == "separately_audited_cost_only":
        lines += [f"另外，v1 提交前 JSON 输入校验问题之前已完成 **{prior['games']} 局预跑、{prior['environment_steps']} 个环境步、{prior['replays']} 份回放**；保留原目录并另立 v2。v1 已记录 provider 请求数为 {prior['recorded_provider_requests']}。这部分单独计成本，不并入正式胜率或新场景数。", ""]
    else:
        lines += ["v1 预跑成本状态：" + prior["status"] + "。", ""]
    lines += ["## 探索任务与下一步", ""]
    task = status["responses"].get("exploration")
    if task:
        value = task["value"]
        lines += ["已得到一项可追溯的 LLM 提案；本次实际内容仅涉及**上层规则顺序调整**，没有形成底层训练任务：", "",
                  f"- 目标模板：`{value['goal_template']}`。",
                  f"- 参照技能：`{value['reference_skill']}`。",
                  f"- 失败假设：{value['failure_hypothesis']}",
                  f"- 建议修改：{value['suggested_change']}",
                  f"- 可能负面影响：{value['possible_harm']}", "",
                  "提案状态为 **proposal_only**，范围为 `upper_rule_order_only`，`lower_training_task_ready=false`。它要求继续使用未修改的旧执行器，不能称为已形成新技能训练任务。下一阶段仍需补齐结构化角色、可计算目标、终止条件、实际辅助奖励及原始动作探索合同，再比较等预算有/无 LLM 引导的底层学习。该提案未在本轮另开试验或替换确认计划。", ""]
    else:
        lines += ["探索提案尚未完成或未通过来源核验。", ""]
    if status["host_gpu_probe"]:
        probe = status["host_gpu_probe"]
        host = probe["value"].get("host_context", {})
        devices = host.get("devices", [])
        lines += [markdown_link("主机 GPU 探测", probe["path"], output) +
                  f" 记录 {len(devices)} 张 GPU；本次实测为 4 张 RTX 4090，探测时显存大部分已占用。普通沙箱中设备不可见不代表主机没有 GPU；学习解释器的 GPU 训练尚未验证。本轮没有接管既有 GPU 任务。", ""]
    lines += ["本轮只覆盖 native Protoss 5v5 的单一生成地图家族，使用共享合法观察；不能据此声称标准 SMAC 多地图优势、底层新技能发现成功或大模型参数演化。", "",
              "## 审计与产物", "",
              markdown_link("冻结协议", study / "protocol.json", output) + "。审计文件中的原始产物哈希在本报告生成前重新核对；重复出现在两份 smoke 审计中的 A 仅计一次。", ""]
    for name in status["audit_sha256"]:
        lines.append("- " + markdown_link(name, study / name, output))
    if status["known_input_ambiguities"]:
        lines += ["", "输入中保留了一处已知歧义：`public_environment.skills` 继承旧摘要值 `off`，同一请求中的 `choices` 与 `decision_contract` 又明确提供现有技能选择。实际模型响应及执行应以记录为准。本轮冻结后保留原始输入，下一轮移除此字段歧义；不能据此解释全部胜负差异。"]
    if status["unfinished_or_invalid"]:
        lines += ["", "## 未完成或未通过核验的项目", ""]
        for item in status["unfinished_or_invalid"]:
            lines.append("- " + item["item"] + "：" + item["error"])
    return "\n".join(lines) + "\n"


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--study", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--status-output", type=Path, required=True)
    parser.add_argument("--partial", action="store_true", help="Explicitly publish an incomplete report with missing/invalid items")
    args = parser.parse_args()
    output, status_output = args.output.resolve(), args.status_output.resolve()
    if output == status_output:
        raise ValueError("报告与状态文件必须使用不同路径")
    for path in (output, status_output):
        if path.exists():
            raise FileExistsError(path)
    status = build_status(args.study, partial=args.partial)
    document = markdown(status, output)
    status["report_path"] = str(output)
    status["report_sha256"] = hashlib.sha256(document.encode("utf-8")).hexdigest()
    for path in (output, status_output):
        path.parent.mkdir(parents=True, exist_ok=True)
    with output.open("x", encoding="utf-8") as stream:
        stream.write(document)
    with status_output.open("x", encoding="utf-8") as stream:
        json.dump(status, stream, ensure_ascii=False, indent=2, allow_nan=False)
        stream.write("\n")
    print(json.dumps({"status": status["status"], "report": str(output), "status_output": str(status_output),
                      "formal_totals": status["formal_totals"], "unfinished": len(status["unfinished_or_invalid"])}, ensure_ascii=False))


if __name__ == "__main__":
    main()
