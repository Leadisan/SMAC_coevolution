"""Predeclared, exploratory paired comparisons. All terms share the same case draws."""

from collections import Counter

import numpy as np

from paper_coev.coev_v5.coordinator_v5 import SPECIALIST
from paper_coev.coev_v5.protocol_v5 import compare

BOOTSTRAP = {"seed": 510120, "draws": 50_000, "unit": "opening", "interval": "percentile_95"}

# Each pair is (target, reference). A_off_S, B_F10_off and B_F00_on replay the
# three final deployments on fresh cases. These bridges change one component at a time.
CONTRASTS = {
    "route_off": ("A_off_S", "A_off_G"),
    "route_R2": ("A_R2_S", "A_R2_G"),
    "route_R3": ("A_R3_S", "A_R3_G"),
    "R2_G": ("A_R2_G", "A_off_G"),
    "R3_G": ("A_R3_G", "A_off_G"),
    "R2_S": ("A_R2_S", "A_off_S"),
    "R3_S": ("A_R3_S", "A_off_S"),
    "version_G": ("A_R3_G", "A_R2_G"),
    "version_S": ("A_R3_S", "A_R2_S"),
    "regroup_F00": ("B_F00_on", "B_F00_off"),
    "regroup_F10": ("B_F10_on", "B_F10_off"),
    "successor_off": ("B_F10_off", "B_F00_off"),
    "successor_on": ("B_F10_on", "B_F00_on"),
    "F11G_minus_F10": ("A_off_G", "B_F10_off"),
    "F11_minus_F10": ("A_off_S", "B_F10_off"),
    "F10_minus_F00": ("B_F10_off", "B_F00_on"),
}
INTERACTIONS = {"1A": ("version_S", "version_G"), "1B": ("regroup_F10", "regroup_F00")}


def arm_summary(result):
    ts = [e["planner_telemetry"] for e in result["episodes"]]
    options = [t["option_result"] for t in ts if t["option_result"] is not None]
    return {
        "n": result["n"],
        "wins": result["wins"],
        "dev_steps": result["steps"]["dev_eval"],
        "triggered": len(options),
        "successes": sum(t["success"] for t in options),
        "handovers": sum(len(t["handovers"]) for t in ts),
        "specialist_used": sum(SPECIALIST in t["skill_beats"] for t in ts),
        "reasons": dict(Counter(t["reason"] for t in options)),
        "mean_option_steps": float(np.mean([t["steps"] for t in options])) if options else None,
        "mean_hp_loss": float(np.mean([t["hp_loss"] for t in options])) if options else None,
    }


def paired_group(results, indices):
    n = len(indices)
    if not n:
        return {"n": 0, "pairs": {}, "interactions": {}}
    sub = {
        k: {"panel_sha256": r["panel_sha256"], "episodes": [r["episodes"][i] for i in indices]}
        for k, r in results.items()
    }
    wins = {k: np.array([int(e["won"]) for e in r["episodes"]]) for k, r in sub.items()}
    rng = np.random.default_rng(BOOTSTRAP["seed"])
    draws = rng.integers(n, size=(BOOTSTRAP["draws"], n), dtype=np.int32)

    def estimate(x):
        # Degenerate empirical bootstrap support does not establish equivalence.
        ci = None
        if np.ptp(x) > 0:
            means = x[draws].mean(axis=1) * 100
            ci = np.percentile(means, [2.5, 97.5]).round(4).tolist()
        return {
            "delta_pp": float(100 * x.sum() / n),
            "ci95_pp": ci,
            "informative_cases": int(np.count_nonzero(x)),
        }

    pairs, diff, interactions = {}, {}, {}
    for key, (target, ref) in CONTRASTS.items():
        stats = compare(sub[ref], sub[target])
        stats["changed_segments_including_weights"] = stats.pop("changed_schedule")
        stats["changed_segments_and_actions"] = stats.pop("jointly_changed")
        diff[key] = wins[target] - wins[ref]
        pairs[key] = dict(target=target, reference=ref, **stats)
        pairs[key].update(estimate(diff[key]))
    for key, (a, b) in INTERACTIONS.items():
        interactions[key] = dict(contrast=f"{a} - {b}", **estimate(diff[a] - diff[b]))
    if not np.array_equal(diff["F11_minus_F10"], diff["route_off"] + diff["F11G_minus_F10"]):
        raise ValueError("inconsistent F11 comparison")
    if not np.array_equal(diff["F10_minus_F00"], diff["successor_off"] - diff["regroup_F00"]):
        raise ValueError("inconsistent F10 comparison")
    return {"n": n, "pairs": pairs, "interactions": interactions}


def analyze(results):
    arms = {k: arm_summary(r) for k, r in results.items()}
    # Eligibility is a function of the public reset observation, never of success or handoff.
    groups = {k: [] for k in ("all", "spread_7_12", "specialist", "spread_7_12_specialist")}
    support = Counter()
    for i, e in enumerate(results["A_off_S"]["episodes"]):
        t = e["planner_telemetry"]
        spread = e["opening_regime"]["spawn_layout"] == "spread"
        eligible = spread and t["eligible"]
        specialist = t["routed_combat_skill"] == SPECIALIST
        bucket = (
            "compact"
            if not spread
            else (
                "spread_7_12"
                if eligible
                else "spread_below7"
                if t["gate_distance"] < 7
                else "spread_above12"
            )
        )
        support[bucket + ("_specialist" if specialist else "_general")] += 1
        groups["all"].append(i)
        if eligible:
            groups["spread_7_12"].append(i)
        if specialist:
            groups["specialist"].append(i)
        if eligible and specialist:
            groups["spread_7_12_specialist"].append(i)
    return {
        "games": sum(a["n"] for a in arms.values()),
        "steps": sum(a["dev_steps"] for a in arms.values()),
        "arms": arms,
        "actual_openings": dict(support),
        "bootstrap": BOOTSTRAP,
        "groups": {k: paired_group(results, indices) for k, indices in groups.items()},
        "scope": "Exploratory development only. Fixed checkpoints. Unadjusted exact paired p-values.",
    }


def markdown(report):
    groups = report["groups"]
    lines = [
        "# BiCoSkill V5.1 冻结技能的开发集诊断",
        "",
        (
            f"共 {groups['all']['n']} 个开局，{report['games']} 次完整对局，"
            f"{report['steps']} 个原生开发评估步。无新训练或模型提案。"
        ),
        "G 表示固定 R2 通用槽，S 表示按阵容路由到 R3 专精槽，其他开局沿用 R2。",
        "",
        "| 方案 | 胜局 | 集结 | 局部达标 | 交接 | 使用专精 |",
        "|---|---:|---:|---:|---:|---:|",
    ]
    for k, a in report["arms"].items():
        lines.append(
            f"| {k} | {a['wins']}/{a['n']} | {a['triggered']} | {a['successes']} | "
            f"{a['handovers']} | {a['specialist_used']} |"
        )
    lines += [
        "",
        "## 全体开局的配对胜率差",
        "",
        "| 比较 | 目标减参照 | 救回 / 丢失 | 差值（百分点） | 95% 区间 | 原始 p |",
        "|---|---|---:|---:|---|---:|",
    ]
    for k, a in groups["all"]["pairs"].items():
        lines.append(
            f"| {k} | {a['target']} − {a['reference']} | {a['saved']} / {a['lost']} | "
            f"{a['delta_pp']:+.2f} | {a['ci95_pp'] or '—'} | {a['p_value']:.4g} |"
        )
    lines += [
        "",
        "## 交互项",
        "",
        (
            "1A 比较 R3 减 R2 集结的收益在 S 与 G 下相差多少。"
            "1B 比较 R1 集结开减关的收益在 F10 与 F00 下相差多少。"
        ),
        "",
        "| 样本 | 个数 | 交互 | 非零项数 | 差值（百分点） | 95% 区间 |",
        "|---|---:|---|---:|---:|---|",
    ]
    for group, result in groups.items():
        for k in INTERACTIONS:
            a = result["interactions"].get(k)
            values = (
                f"{a['informative_cases']} | {a['delta_pp']:+.2f} | {a['ci95_pp'] or '—'}"
                if a
                else "— | — | —"
            )
            lines.append(f"| {group} | {result['n']} | {k} | {values} |")
    lines += [
        "",
        (
            "全体开局为主，子集按首帧观测划分且相互重叠。区间按开局配对重采样 50,000 次。"
            "空组或经验差值恒定时省略区间。McNemar 双侧检验未经多重校正。"
        ),
        ("单次训练的开发诊断不估计训练种子方差，无法单独识别训练预算效应。候选需要另用独立开发集验证。"),
        "",
        "[完整统计、耗时与损耗](summary.json) · [协议](protocol.json) · [逐局记录](evals/)",
        "",
    ]
    return "\n".join(lines)
