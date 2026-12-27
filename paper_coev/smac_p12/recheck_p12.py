"""Independent read-only scoring & verification for sealed SMACv2 P12 (`recheck_p12.py`).

Does NOT modify any file covered by `*.sha256`, `sealed.json`, or `held/`.
Note: `play.evaluate()` batches in steps of `N = 8`, so `OOD = 60` recorded `64` episodes
(`SHIFT..SHIFT+63`); this scorer strictly truncates to the pre-registered `n = 60`
(`SHIFT..SHIFT+59`) matching `sealed.json["panels"]` and verifies 100% paired `initial_state_hash`.
"""
import csv
import json
import sys
from pathlib import Path
import numpy as np

P12 = Path(__file__).resolve().parent
ROOT = P12.parents[1]
for p in (str(P12), str(ROOT)):
    if p not in sys.path:
        sys.path.insert(0, p)

from audit import *
from paper_coev.craft_p7.paired7 import pc, summarize


def write_csv(n, rows):
    with (Z / n).open("w", encoding="utf-8-sig") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)


def contrasts_p12(wins):
    p = {
        "gain": wins["11"] - wins["00"],
        "D_given_T": wins["11"] - wins["10"],
        "T_given_D": wins["11"] - wins["01"],
        "feedback": wins["11"] - wins["open"],
        "ppo": wins["11"] - wins["ppo"],
        "interaction": wins["11"] - wins["10"] - wins["01"] + wins["00"],
    }
    b = {
        "ippo": wins["11"] - wins["ippo"],
        "T_only": wins["10"] - wins["00"],
        "D_only": wins["01"] - wins["00"],
        "open_vs_ppo": wins["open"] - wins["ppo"],
        "base": wins["11"] - wins["base"],
    }
    return p, b


def run():
    # 1. Verify all 4 sealed SHA-256 manifests untouched
    for m in ("base", "coach", "train", "analysis"):
        for line in (Z / f"{m}.sha256").read_text().splitlines():
            h, p_str = line.split(maxsplit=1)
            assert sha(Path(p_str)) == h, f"Manifest mismatch: {p_str}"

    seal = read(Z / "sealed.json")
    stamp = sha(Z / "sealed.json")
    assert seal["analysis"] == sha(Z / "analysis.sha256") and seal["deploy"] == digest(config())
    assert (Z / "logs/blind.exit").read_text().strip() == "0"

    rows = []
    programs = []
    result = {}
    seen = set(seal["dev"] + seal["training_hashes"])
    blocks = [np.asarray([i for i, s in enumerate(SEEDS) if ck(s) == p]) for p in sorted({ck(s) for s in SEEDS})]
    assert len(blocks) == 3 and sum(len(g) for g in blocks) == len(SEEDS)

    for tag, plans in config().items():
        first, n = (IDFIRST, TEST) if tag == "id" else (SHIFT, OOD)
        reference = None
        out = {}
        for a, cfg in plans.items():
            out[a] = []
            for s in SEEDS:
                d = read(Z / "held" / str(s) / tag / (a + ".json"))
                assert d["stamp"] == stamp and d["variant"] == a and d["tag"] == tag and d["seed"] == s and d["k"] == cfg["stage"]
                e_all = d["episodes"]
                assert len(e_all) >= n
                e = e_all[:n]
                assert [v["seed"] for v in e] == list(range(first, first + n))
                hashes = [v["initial_state_hash"] for v in e]
                if reference is None:
                    assert len(set(hashes)) == n and not seen.intersection(hashes)
                    seen.update(hashes)
                    reference = hashes
                assert hashes == reference
                policy = read(path(s) / (d["k"] + ".json"))
                lib = [dict(x) for x in policy["bank"]]
                tac = dict(
                    route=list(policy["tactics"].get("route", [])),
                    revise_gate=list(policy["tactics"].get("revise_gate", [])),
                )
                if a in ("neither", "noT"):
                    tac = blank()
                if a in ("neither", "noD"):
                    n_init = len(read(path(s) / "init1.json")["bank"])
                    off_names = {v["name"] for v in lib[n_init:]}
                    tac["revise_gate"] = [x for x in tac["revise_gate"] if x["name"] not in off_names]
                    for v in lib[n_init:]:
                        v["gate"] = "0"
                assert digest(lib) == d["bank"] and digest(tac) == d["tactics"]
                out[a].append([])
                for v in e:
                    x = details(v)
                    assert 0 < x["ticks"] <= 200 and x["win"] in (0, 1)
                    assert v["shift"] == (tag == "ood") and v["far"] == (v["seed"] % 4 >= 2)
                    row = dict(
                        seed=s,
                        model=ck(s).parts[-4] if "seed_" in ck(s).parts[-4] else ck(s).parts[-3],
                        arm=a,
                        tag=tag,
                        layout=v["seed"],
                        initial=v["initial_state_hash"],
                        far=int(v["far"]),
                        role=v["vanguard"],
                        **x,
                    )
                    rows.append(row)
                    out[a][-1].append(row)

        def attr(k):
            return {a: np.array([[r[k] for r in team] for team in episodes]) for a, episodes in out.items()}

        wins = attr("win")
        w2_4p = attr("w2_4p")
        w2_5p = attr("w2_5p")
        for g in blocks:
            assert np.all(wins["base"][g] == wins["base"][g[0]])
        p, b = contrasts_p12(wins)
        if tag == "id":
            for k in ("noT", "noD", "neither"):
                b[k] = wins["11"] - wins[k]
            b["switch_interaction"] = wins["11"] - wins["noT"] - wins["noD"] + wins["neither"]
            b["w2_4p_gain_vs_base"] = w2_4p["11"] - w2_4p["base"]
            b["w2_4p_vs_open"] = w2_4p["11"] - w2_4p["open"]
            b["w2_4p_vs_ppo"] = w2_4p["11"] - w2_4p["ppo"]
        strata = [np.arange(i, n, 4) for i in range(4)]
        opts = dict(columns=strata, seeds=blocks, seed=321108)

        def total(a, y):
            w4 = w2_4p[a] > 0
            w5 = w2_5p[a] > 0
            return dict(
                wins=int(y.sum()),
                n=int(y.size),
                pct=pc(y),
                by_seed=y.sum(1).tolist(),
                per_checkpoint=[pc(y[ix]) for ix in blocks],
                near=int(y[:, np.arange(n) % 4 < 2].sum()),
                far=int(y[:, np.arange(n) % 4 >= 2].sum()),
                stalker=int(y[:, ::2].sum()),
                zealot=int(y[:, 1::2].sum()),
                w2_4p=int(w4.sum()),
                w2_4p_pct=pc(w4),
                w2_5p=int(w5.sum()),
                win_given_w2_4p=int(y[w4].sum()),
                loss_given_w2_4p=int((1 - y[w4]).sum()),
                win_without_w2_4p=int(y[~w4].sum()),
                n_without_w2_4p=int((~w4).sum()),
            )

        result[tag] = dict(
            totals={a: total(a, y) for a, y in wins.items()},
            primary=summarize(p, tag == "id", **opts),
            secondary=summarize(b, False, **opts),
        )

    for s in SEEDS:
        for a, r, k in tasks():
            x = read(path(s) / (k + ".json"))
            old = read(path(s) / (key(a, r - 1) + ".json"))
            programs.append(
                dict(
                    seed=s,
                    k=k,
                    round=r,
                    add=len(x["bank"]) - len(old["bank"]),
                    library=len(x["bank"]),
                    distinguishable=sum(v[1] > 0 for v in x["usage"]),
                    updated=sum(v > 0 for v in x["weight_update"]),
                    features=len(x["weights"]),
                    routes=len(x["tactics"].get("route", [])),
                    revise_gates=len(x["tactics"].get("revise_gate", [])),
                    step=sum(g["steps"] for g in x["ledger"]),
                    games=sum(g["games"] for g in x["ledger"]),
                    dev_wins=sum(e["win"] for e in x["dev"]),
                    dev_w2_4p=sum(int(e.get("w2_tick", -1) >= 0 and e.get("alive_at_w2", 0) >= 4) for e in x["dev"]),
                )
            )
    write_csv("episodes.csv", rows)
    write_csv("programs.csv", programs)
    save(Z / "outcomes.json", result)

    id_rows = [r for r in rows if r["tag"] == "id"]
    def panel_arr(k):
        rr = sorted([r for r in id_rows if r["arm"] == k], key=lambda r: (r["seed"], r["layout"]))
        return np.array([int(r["win"]) for r in rr]).reshape(len(SEEDS), TEST)
    full = panel_arr("11")
    strata_data = {}
    groups = [np.arange(k, TEST, 4) for k in range(4)]
    half = TEST // 2
    for key_cmp in ("10", "01", "open", "ppo", "ippo", "noD", "noT"):
        diff = full - panel_arr(key_cmp)
        balanced = {
            name: diff[:, np.concatenate([groups[j] for j in ids])]
            for name, ids in [("near", [0, 1]), ("far", [2, 3]), ("stalker", [0, 2]), ("zealot", [1, 3])]
        }
        original = {name: diff[:, gr] for name, gr in zip(["stalker_near", "zealot_near", "stalker_far", "zealot_far"], groups)}
        out_s = summarize(original, seeds=blocks, seed=321209)
        out_s.update(summarize(balanced, seeds=blocks, columns=[np.arange(half // 2), np.arange(half // 2, half)], seed=321213))
        sector = np.where(np.arange(TEST) % 4 >= 2, 2, -2)
        out_s["far_minus_near"] = summarize(dict(gap=diff * sector[None, :]), columns=groups, seeds=blocks, seed=321220)["gap"]
        strata_data[key_cmp] = out_s
    save(Z / "strata.json", strata_data)

    reqs = read(Z / "requests.json")
    in_tok = sum(r.get("usage", {}).get("input_tokens", 0) for r in reqs)
    out_tok = sum(r.get("usage", {}).get("output_tokens", 0) for r in reqs)
    rep_models = sorted({str(r.get("model_reported")) for r in reqs})
    save(Z / "costs.json", dict(calls=len(reqs), reported_models=rep_models, input_tokens=in_tok, output_tokens=out_tok))

    tid = result["id"]["totals"]
    tood = result["ood"]["totals"]
    pid = result["id"]["primary"]
    sid = result["id"]["secondary"]
    pood = result["ood"]["primary"]
    n_id = len(SEEDS) * TEST
    n_ood = len(SEEDS) * OOD
    steps_per_path = 3 * BATCHES * N * H
    md = [
        "# BiCoSkill 第十二轮 (`P12`) · SMACv2 连续双波战损与干净 T/D 解耦 (`gemini-4-neon-high`)",
        "",
        f"- **训练预算**：每路径每队 `{steps_per_path:,}` 联合原生环境步（3 轮 × {BATCHES} 批 × 512 步），`{len(SEEDS)}` 个微调种子（3 个独立底座各 `{len(SEEDS)//3}` 次），`DEV = {DEV}`。",
        f"- **LLM 账本**：`{len(reqs)}` 次隔离零工具请求（返回模型 `{rep_models}`），输入 `{in_tok:,}` token / 输出 `{out_tok:,}` token，零语法丢弃。",
        "- **四项结构性改进**：① 原生外生双波连续战损遭遇（打破 99.6% 第二波存活饱和，且移除提示词中的第二波阵容剧透）；② 纯局部关系特征 DSL（`wx/wy/whp` 受威胁队友绑定、`ecol/tcol/clump` 巨像溅射感知、`focus` 协同射程计数、`approach` 接敌机会成本）；③ 干净 T/D 通道解耦（移除手写无学习 `priority`，`T` 仅做已学技能 `revise_gate` + `route`）；④ `R1(D1) → R2(T2+D2) → R3(T3+PPO共训)` 全闭环。",
        "- **封存复算说明**：`evaluate()` 按 `N=8` 批执行，`OOD=60` 实际落盘 64 局（`SHIFT..SHIFT+63`）；为保持所有 `*.sha256`、`sealed.json` 与 `held/` 原始封存零改动，独立复算脚本 `recheck_p12.py` 严格截取预注册的前 `60` 局（`SHIFT..SHIFT+59`）并核验 100% 初态哈希一致。",
        "",
        f"## 一、主表（主面板 {n_id} 局 + `3s1z1c` 异构异向迁移 {n_ood} 局）",
        "",
        f"| 组别 | 主面板胜局 / {n_id} (胜率) | `w2_4p` 到达率 | `win \\| w2_4p` | `win \\| <4` | near | far | OOD 迁移 / {n_ood} (胜率) |",
        "|---|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for ak, lbl in [
        ("base", "共享初始基座 (`base`)"),
        ("ippo", "全员去中心化 IPPO (`ippo`)"),
        ("ppo", "全员中心化 CTDE MAPPO (`ppo`)"),
        ("00", "`00` 保留首轮库续训"),
        ("01", "`01` 仅持续新增技能 D"),
        ("10", "`10` 仅动态重组战术 T"),
        ("open", "`open` 开环预定课程 (无中途反馈)"),
        ("11", "**`11` BiCoSkill 完整双向协同**"),
    ]:
        t = tid[ak]
        o = tood[ak]
        w2_conv = round(100.0 * t["win_given_w2_4p"] / max(1, t["w2_4p"]), 1)
        nw_conv = round(100.0 * t["win_without_w2_4p"] / max(1, t["n_without_w2_4p"]), 1)
        md.append(
            f"| {lbl} | {t['wins']}/{n_id} ({t['pct']:.2f}%) | {t['w2_4p']}/{n_id} ({t['w2_4p_pct']:.1f}%) | "
            f"{t['win_given_w2_4p']}/{t['w2_4p']} ({w2_conv:.1f}%) | {t['win_without_w2_4p']}/{t['n_without_w2_4p']} ({nw_conv:.1f}%) | "
            f"{t['near']} | {t['far']} | {o['wins']}/{n_ood} ({o['pct']:.2f}%) |"
        )
    md += [
        "",
        "## 二、六项主比较（`11` 减对照，20,000 次双向分层配对重采样）",
        "",
        "| 估计量 | 差值 (pp) | 未校正 95% CI (`ci95`) | 六项 Bonferroni 校正 95% CI (`adjusted`) | 正 / 负种子 | 救回 / 丢失 |",
        "|---|---:|---:|---:|---:|---:|",
    ]
    for ck_k, lbl in [
        ("gain", "`11 − 00` (两项更新合计)"),
        ("D_given_T", "`11 − 10` (给定 T 再加下游技能 D)"),
        ("T_given_D", "`11 − 01` (给定 D 再加适用域重组 T)"),
        ("feedback", "`11 − open` (闭环中途反馈价值)"),
        ("ppo", "`11 − ppo` (相对同预算 CTDE MAPPO)"),
        ("interaction", "交互项 `11−10−01+00`"),
    ]:
        s_v = pid[ck_k]
        ci = s_v["ci95"]
        adj = s_v["adjusted"]
        sv_ls = f"{s_v.get('saved','—')} / {s_v.get('lost','—')}"
        md.append(
            f"| {lbl} | {s_v['pp']:+.2f} | [{ci[0]:+.2f}, {ci[1]:+.2f}] | **[{adj[0]:+.2f}, {adj[1]:+.2f}]** | "
            f"{s_v.get('positive','?')} / {s_v.get('negative','?')} | {sv_ls} |"
        )
    md += [
        "",
        "## 三、次要比较、冻结消融与 `3s1z1c` 迁移对比（`11` 减对照）",
        "",
        "| 项目 | 差值 (pp) | 未校正 95% CI (`ci95`) | 正 / 负种子 | 救回 / 丢失 |",
        "|---|---:|---:|---:|---:|",
    ]
    for ck_k, lbl in [
        ("ippo", "`11 − ippo` (相对同预算 IPPO)"),
        ("noD", "`11 − noD` (冻结关闭 R2 新增 D)"),
        ("noT", "`11 − noT` (冻结关闭 T 门控/路由)"),
        ("neither", "`11 − neither` (同时关闭 T 与新增 D)"),
        ("switch_interaction", "冻结开关交互项"),
        ("T_only", "`10 − 00` (仅 T 增益)"),
        ("D_only", "`01 − 00` (仅 D 增益)"),
        ("open_vs_ppo", "`open − ppo`"),
        ("w2_4p_gain_vs_base", "`w2_4p` 到达率提升 (`11 − base`)"),
        ("w2_4p_vs_ppo", "`w2_4p` 到达率提升 (`11 − ppo`)"),
        ("w2_4p_vs_open", "`w2_4p` 到达率提升 (`11 − open`)"),
    ]:
        s_v = sid[ck_k]
        ci = s_v["ci95"]
        sv_ls = f"{s_v.get('saved','—')} / {s_v.get('lost','—')}"
        md.append(f"| {lbl} | {s_v['pp']:+.2f} | [{ci[0]:+.2f}, {ci[1]:+.2f}] | {s_v.get('positive','?')} / {s_v.get('negative','?')} | {sv_ls} |")
    for ck_k, lbl in [
        ("feedback", "OOD `11 − open`"),
        ("D_given_T", "OOD `11 − 10`"),
        ("T_given_D", "OOD `11 − 01`"),
        ("ppo", "OOD `11 − ppo`"),
    ]:
        s_v = pood[ck_k]
        ci = s_v["ci95"]
        sv_ls = f"{s_v.get('saved','—')} / {s_v.get('lost','—')}"
        md.append(f"| {lbl} | {s_v['pp']:+.2f} | [{ci[0]:+.2f}, {ci[1]:+.2f}] | {s_v.get('positive','?')} / {s_v.get('negative','?')} | {sv_ls} |")

    md += [
        "",
        "## 四、近远分层净收益与抵消复核（`11` 减对照，pp）",
        "",
        "| 对照 | `near` | `far` | `far − near` | `stalker_near` | `stalker_far` | `zealot_near` | `zealot_far` |",
        "|---|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for kc in ("10", "01", "open", "ppo", "ippo", "noD", "noT"):
        st = strata_data[kc]
        md.append(
            f"| `{kc}` | {st['near']['pp']:+.2f} | {st['far']['pp']:+.2f} | {st['far_minus_near']['pp']:+.2f} | "
            f"{st['stalker_near']['pp']:+.2f} | {st['stalker_far']['pp']:+.2f} | "
            f"{st['zealot_near']['pp']:+.2f} | {st['zealot_far']['pp']:+.2f} |"
        )
    (Z / "REPORT.md").write_text("\n".join(md) + "\n", encoding="utf-8")
    print((Z / "REPORT.md").read_text())
    print("COMPLETE_ROWS:", len(rows))


if __name__ == "__main__":
    run()
