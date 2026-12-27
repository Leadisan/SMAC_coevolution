"""Paired 16-cell stratified two-way bootstrap scoring for SMACv2 P13 (3-round factorial + Round-2 cross-exchange)."""
from audit import *
from paper_coev.craft_p7.paired7 import pc, summarize
import csv


def write(n, rows):
    with (Z / n).open("w", encoding="utf-8-sig") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)


def contrasts_p13(wins):
    p = {
        "gain": wins["11"] - wins["00"],
        "D_given_T": wins["11"] - wins["10"],
        "T_given_D": wins["11"] - wins["01"],
        "feedback": wins["11"] - wins["open"],
        "ppo": wins["11"] - wins["ppo"],
        "interaction": wins["11"] - wins["10"] - wins["01"] + wins["00"],
    }
    ex = {
        "ex_D_marginal": 0.5 * ((wins["FF2"] - wins["FO2"]) + (wins["OF2"] - wins["OO2"])),
        "ex_T_marginal": 0.5 * ((wins["FF2"] - wins["OF2"]) + (wins["FO2"] - wins["OO2"])),
        "ex_FF_minus_FO": wins["FF2"] - wins["FO2"],
        "ex_FF_minus_OF": wins["FF2"] - wins["OF2"],
        "ex_FF_minus_OO": wins["FF2"] - wins["OO2"],
        "ex_interaction": wins["FF2"] - wins["FO2"] - wins["OF2"] + wins["OO2"],
    }
    b = {
        "T_only": wins["10"] - wins["00"],
        "D_only": wins["01"] - wins["00"],
        "open_vs_ppo": wins["open"] - wins["ppo"],
        "base": wins["11"] - wins["base"],
        "ex_FO_minus_OO": wins["FO2"] - wins["OO2"],
        "ex_OF_minus_OO": wins["OF2"] - wins["OO2"],
    }
    return p, ex, b


def run():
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
        panel_meta = [panel(first + i)["meta"] for i in range(n)]
        cells = np.array([m["cell"] for m in panel_meta], int)
        strata = [np.flatnonzero(cells == c) for c in range(16)]
        assert all(len(gr) == n // 16 for gr in strata)

        for a, cfg in plans.items():
            out[a] = []
            for s in SEEDS:
                d = read(Z / "held" / str(s) / tag / (a + ".json"))
                assert d["stamp"] == stamp and d["variant"] == a and d["tag"] == tag and d["seed"] == s and d["k"] == cfg["stage"]
                e = d["episodes"]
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
                    assert v["shift"] == (tag == "ood")
                    row = dict(
                        seed=s,
                        model=ck(s).parts[-4] if "seed_" in ck(s).parts[-4] else ck(s).parts[-3],
                        arm=a,
                        tag=tag,
                        layout=v["seed"],
                        initial=v["initial_state_hash"],
                        cell=int(v["cell"]),
                        vanguard=v["vanguard"],
                        early_stalker=int(v["early_stalker"]),
                        contact_stalker=int(v["contact_stalker"]),
                        reserve_same_side=int(v["reserve_same_side"]),
                        **x,
                    )
                    rows.append(row)
                    out[a][-1].append(row)

        def attr(k):
            return {a: np.array([[r[k] for r in team] for team in episodes]) for a, episodes in out.items()}

        wins = attr("win")
        lead10 = attr("lead_alive_t10")
        for g in blocks:
            assert np.all(wins["base"][g] == wins["base"][g[0]])
        p, ex, b = contrasts_p13(wins)
        if tag == "id":
            for k in ("noT", "noD", "neither"):
                b[k] = wins["11"] - wins[k]
            b["switch_interaction"] = wins["11"] - wins["noT"] - wins["noD"] + wins["neither"]
        opts = dict(columns=strata, seeds=blocks, seed=331108)

        is_vs = np.array([m["vanguard"] == "stalker" for m in panel_meta], bool)
        is_es = np.array([bool(m["early_stalker"]) for m in panel_meta], bool)
        is_fs = np.array([bool(m["contact_stalker"]) for m in panel_meta], bool)
        is_al = np.array([bool(m["reserve_same_side"]) for m in panel_meta], bool)

        def total(a, y):
            return dict(
                wins=int(y.sum()),
                n=int(y.size),
                pct=pc(y),
                by_seed=y.sum(1).tolist(),
                per_checkpoint=[pc(y[ix]) for ix in blocks],
                vanguard_s=int(y[:, is_vs].sum()),
                vanguard_z=int(y[:, ~is_vs].sum()),
                early_s=int(y[:, is_es].sum()),
                early_zz=int(y[:, ~is_es].sum()),
                front_s=int(y[:, is_fs].sum()),
                front_zz=int(y[:, ~is_fs].sum()),
                reserve_same=int(y[:, is_al].sum()),
                reserve_opp=int(y[:, ~is_al].sum()),
                lead_alive_t10_pct=pc(lead10[a]),
            )

        result[tag] = dict(
            totals={a: total(a, y) for a, y in wins.items()},
            primary=summarize(p, tag == "id", **opts),
            exchange=summarize(ex, tag == "id", **opts),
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
                )
            )
    write("episodes.csv", rows)
    write("programs.csv", programs)
    save(Z / "outcomes.json", result)

    # Four-factor breakdown on ID panel
    id_rows = [r for r in rows if r["tag"] == "id"]
    panel_id = [panel(IDFIRST + i)["meta"] for i in range(TEST)]
    id_cells = np.array([m["cell"] for m in panel_id], int)
    id_strata = [np.flatnonzero(id_cells == c) for c in range(16)]

    def panel_arr(k):
        rr = sorted([r for r in id_rows if r["arm"] == k], key=lambda r: (r["seed"], r["layout"]))
        return np.array([int(r["win"]) for r in rr]).reshape(len(SEEDS), TEST)

    factor_masks = dict(
        vanguard_s=np.array([m["vanguard"] == "stalker" for m in panel_id], bool),
        vanguard_z=np.array([m["vanguard"] == "zealot" for m in panel_id], bool),
        early_s=np.array([bool(m["early_stalker"]) for m in panel_id], bool),
        early_zz=np.array([not bool(m["early_stalker"]) for m in panel_id], bool),
        front_s=np.array([bool(m["contact_stalker"]) for m in panel_id], bool),
        front_zz=np.array([not bool(m["contact_stalker"]) for m in panel_id], bool),
        reserve_same=np.array([bool(m["reserve_same_side"]) for m in panel_id], bool),
        reserve_opp=np.array([not bool(m["reserve_same_side"]) for m in panel_id], bool),
    )

    strata_data = {}
    for pair_name, a1, a2 in [
        ("11_vs_10", "11", "10"),
        ("11_vs_01", "11", "01"),
        ("11_vs_open", "11", "open"),
        ("11_vs_ppo", "11", "ppo"),
        ("FF2_vs_FO2", "FF2", "FO2"),
        ("FF2_vs_OF2", "FF2", "OF2"),
        ("FF2_vs_OO2", "FF2", "OO2"),
    ]:
        diff = panel_arr(a1) - panel_arr(a2)
        out_s = {}
        for fn, mask in factor_masks.items():
            sub_idx = np.flatnonzero(mask)
            sub_cells = id_cells[sub_idx]
            sub_cols = [np.flatnonzero(sub_cells == c) for c in sorted(set(sub_cells.tolist()))]
            out_s[fn] = summarize({fn: diff[:, sub_idx]}, columns=sub_cols, seeds=blocks, seed=331209)[fn]
        strata_data[pair_name] = out_s
    save(Z / "strata.json", strata_data)

    reqs = read(Z / "requests.json")
    in_tok = sum(r.get("usage", {}).get("input_tokens", 0) for r in reqs)
    out_tok = sum(r.get("usage", {}).get("output_tokens", 0) for r in reqs)
    rep_models = sorted({str(r.get("model_reported")) for r in reqs})
    save(Z / "costs.json", dict(calls=len(reqs), model_requested=MODEL, effort=EFFORT, reported_models=rep_models, input_tokens=in_tok, output_tokens=out_tok))

    tid = result["id"]["totals"]
    tood = result["ood"]["totals"]
    pid = result["id"]["primary"]
    eid = result["id"]["exchange"]
    sid = result["id"]["secondary"]
    n_id = len(SEEDS) * TEST
    n_ood = len(SEEDS) * OOD
    steps_per_path = 3 * BATCHES * N * H
    md = [
        "# 上下层协同演化 SMACv2 第十三轮 (`P13`) 实验报告（`1+2+2` 分阶段接敌 · 等容量 · 纯旧技能重部署 · `gpt-6.3-astra high`）",
        "",
        f"- **训练预算**：每路径每队 `{steps_per_path:,}` 联合原生环境步（3 轮 × {BATCHES} 批 × 512 步；Round-2 交叉交换路径每队 `{2*BATCHES*N*H:,}` 步），`{len(SEEDS)}` 个独立种子（3 个独立 `bc_20k` 底座各 `{len(SEEDS)//3}` 次），`DEV = {DEV}`（16 格 × 4 局）。",
        f"- **上层模型**：`{MODEL}` (`effort={EFFORT}`)，共 `{len(reqs)}` 次隔离零工具请求，输入 `{in_tok:,}` token / 输出 `{out_tok:,}` token（`FO2` / `OF2` 零额外 LLM 调用）。",
        "- **三项核心改进**：① `1+2+2` 2s3z 镜像分阶段接敌几何（全 10 单位 `t=0` 原生出场、16 均衡单元、零脚本增援）+ `3s2z` 组合偏移 OOD；② 严格等容量技能/特征预算（每轮新增精确 `2` 技能 × `4` 特征 = `8` 列，消除 `p9_exchange` 容量混杂）+ 对比探索提示词 (`next_smac/exploration.txt`)；③ 纯 `T/D` 分离（移除手写 `priority`，`T` 仅保留 `revise_gate + route`），同时在同一协议下运行 Round-2 四向交叉交换 (`FF2/FO2/OF2/OO2`) 与完整 3 轮因子对照 (`00/01/10/11/open/ppo`)。",
        "",
        f"## 一、完整 3 轮主表（ID `2s3z` {n_id} 局 + OOD `3s2z` {n_ood} 局）",
        "",
        f"| 组别 | ID 胜局 / {n_id} (胜率) | 先锋 `t=10` 存活 | 先锋 Stalker / Zealot | 早期含 Stalker / 双 Zealot | OOD `3s2z` / {n_ood} (胜率) |",
        "|---|---:|---:|---:|---:|---:|",
    ]
    for ak, lbl in [
        ("base", "共享初始基座 (`base`)"),
        ("ppo", "同预算 CTDE MAPPO (`ppo`)"),
        ("00", "`00` 保留首轮库续训"),
        ("01", "`01` 仅持续新增技能 D"),
        ("10", "`10` 仅动态重组战术 T"),
        ("open", "`open` 开环预定课程 (无中途反馈)"),
        ("11", "**`11` 完整双向协同演化**"),
    ]:
        t = tid[ak]
        o = tood[ak]
        md.append(
            f"| {lbl} | {t['wins']}/{n_id} ({t['pct']:.2f}%) | {t['lead_alive_t10_pct']:.1f}% | "
            f"{t['vanguard_s']} / {t['vanguard_z']} | {t['early_s']} / {t['early_zz']} | {o['wins']}/{n_ood} ({o['pct']:.2f}%) |"
        )
    md += [
        "",
        "## 二、3 轮六项主比较（`11` 减对照，16 格双向分层配对重采样）",
        "",
        "| 估计量 | 差值 (pp) | 未校正 95% CI | 六项 Bonferroni 校正 95% CI | 正 / 负种子 | 救回 / 丢失 |",
        "|---|---:|---:|---:|---:|---:|",
    ]
    for ck_k, lbl in [
        ("gain", "`11 − 00` (两项更新合计)"),
        ("D_given_T", "`11 − 10` (给定 T 再加下游技能 D)"),
        ("T_given_D", "`11 − 01` (给定 D 再加旧技能重部署 T)"),
        ("feedback", "`11 − open` (闭环中途反馈总价值)"),
        ("ppo", "`11 − ppo` (相对同预算 MAPPO)"),
        ("interaction", "交互项 `11−10−01+00`"),
    ]:
        s_v = pid[ck_k]
        ci, adj = s_v["ci95"], s_v["adjusted"]
        md.append(
            f"| {lbl} | {s_v['pp']:+.2f} | [{ci[0]:+.2f}, {ci[1]:+.2f}] | **[{adj[0]:+.2f}, {adj[1]:+.2f}]** | "
            f"{s_v.get('positive','?')} / {s_v.get('negative','?')} | {s_v.get('saved','—')} / {s_v.get('lost','—')} |"
        )
    md += [
        "",
        f"## 三、Round-2 严格等容量交叉交换（`16` 特征列完全对齐、零 `priority`、零额外 LLM 调用）",
        "",
        f"| 交叉组 | 战术来源 (`revise_gate+route`) | 技能需求来源 (`2×4` 精确匹配) | ID 胜局 / {n_id} (胜率) | OOD `3s2z` / {n_ood} (胜率) |",
        "|---|---|---|---:|---:|",
    ]
    for ak, t_src, d_src in [
        ("FF2", "反馈 (`joint2`)", "反馈 (`joint2`)"),
        ("FO2", "反馈 (`joint2`)", "初始开环 (`open2`)"),
        ("OF2", "初始开环 (`open2`)", "反馈 (`joint2`)"),
        ("OO2", "初始开环 (`open2`)", "初始开环 (`open2`)"),
    ]:
        t = tid[ak]
        o = tood[ak]
        md.append(f"| **`{ak}`** | {t_src} | {d_src} | {t['wins']}/{n_id} ({t['pct']:.2f}%) | {o['wins']}/{n_ood} ({o['pct']:.2f}%) |")
    md += [
        "",
        "| 交叉交换估计量 | 差值 (pp) | 未校正 95% CI | Bonferroni 校正 95% CI | 正 / 负种子 |",
        "|---|---:|---:|---:|---:|",
    ]
    for ek, lbl in [
        ("ex_D_marginal", "底层反馈改善技能需求主效应 `0.5*((FF2−FO2)+(OF2−OO2))`"),
        ("ex_T_marginal", "底层反馈改善旧技能重部署主效应 `0.5*((FF2−OF2)+(FO2−OO2))`"),
        ("ex_FF_minus_FO", "`FF2 − FO2` (给定反馈战术，反馈需求 vs 初始需求)"),
        ("ex_FF_minus_OF", "`FF2 − OF2` (给定反馈需求，反馈重部署 vs 初始重部署)"),
        ("ex_FF_minus_OO", "`FF2 − OO2` (Round-2 完整闭环 vs 开环)"),
        ("ex_interaction", "交叉交换交互项 `FF2−FO2−OF2+OO2`"),
    ]:
        s_v = eid[ek]
        ci, adj = s_v["ci95"], s_v["adjusted"]
        md.append(
            f"| {lbl} | {s_v['pp']:+.2f} | [{ci[0]:+.2f}, {ci[1]:+.2f}] | **[{adj[0]:+.2f}, {adj[1]:+.2f}]** | "
            f"{s_v.get('positive','?')} / {s_v.get('negative','?')} |"
        )
    md += [
        "",
        "## 四、次要比较与冻结消融（`113` 减对照）",
        "",
        "| 项目 | 差值 (pp) | 未校正 95% CI | 正 / 负种子 | 救回 / 丢失 |",
        "|---|---:|---:|---:|---:|",
    ]
    for ck_k, lbl in [
        ("noD", "`11 − noD` (冻结关闭 R2 新增 D)"),
        ("noT", "`11 − noT` (冻结关闭 T 门控/路由)"),
        ("neither", "`11 − neither` (同时关闭 T 与新增 D)"),
        ("switch_interaction", "冻结开关交互项"),
        ("T_only", "`10 − 00` (仅 T 增益)"),
        ("D_only", "`01 − 00` (仅 D 增益)"),
        ("open_vs_ppo", "`open − ppo`"),
    ]:
        s_v = sid[ck_k]
        ci = s_v["ci95"]
        md.append(
            f"| {lbl} | {s_v['pp']:+.2f} | [{ci[0]:+.2f}, {ci[1]:+.2f}] | "
            f"{s_v.get('positive','?')} / {s_v.get('negative','?')} | {s_v.get('saved','—')} / {s_v.get('lost','—')} |"
        )
    md += [
        "",
        "## 五、四维场景因子净收益拆解（pp）",
        "",
        "| 对比 | `vanguard_s` | `vanguard_z` | `early_s` | `early_zz` | `front_s` | `front_zz` | `reserve_same` | `reserve_opp` |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for pair_name in ("11_vs_10", "11_vs_01", "11_vs_open", "11_vs_ppo", "FF2_vs_FO2", "FF2_vs_OF2", "FF2_vs_OO2"):
        st = strata_data[pair_name]
        md.append(
            f"| `{pair_name}` | {st['vanguard_s']['pp']:+.2f} | {st['vanguard_z']['pp']:+.2f} | "
            f"{st['early_s']['pp']:+.2f} | {st['early_zz']['pp']:+.2f} | "
            f"{st['front_s']['pp']:+.2f} | {st['front_zz']['pp']:+.2f} | "
            f"{st['reserve_same']['pp']:+.2f} | {st['reserve_opp']['pp']:+.2f} |"
        )
    (Z / "REPORT.md").write_text("\n".join(md) + "\n", encoding="utf-8")
    print("PRIMARY:", json.dumps(result["id"]["primary"], indent=2))
    print("EXCHANGE:", json.dumps(result["id"]["exchange"], indent=2))
    print("complete", len(rows))


if __name__ == "__main__":
    run()
