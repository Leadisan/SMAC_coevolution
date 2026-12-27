from audit import *
from paper_coev.craft_p7.paired7 import pc, summarize
import csv


def write(n, rows):
    with (Z / n).open("w", encoding="utf-8-sig") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)


def contrasts_p8(wins):
    p = {
        "gain": wins["11"] - wins["00"],
        "D_given_T": wins["11"] - wins["10"],
        "T_given_D": wins["11"] - wins["01"],
        "feedback": wins["11"] - wins["open"],
        "ppo": wins["11"] - wins["ppo"],
        "interaction": wins["11"] - wins["10"] - wins["01"] + wins["00"],
    }
    b = {
        "T_only": wins["10"] - wins["00"],
        "D_only": wins["01"] - wins["00"],
        "open_vs_ppo": wins["open"] - wins["ppo"],
        "base": wins["11"] - wins["base"],
    }
    return p, b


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
    assert [len(g) for g in blocks] == [3, 3, 2]

    for tag, plans in config().items():
        first, n = (IDFIRST, TEST) if tag == "id" else (SHIFT, OOD)
        reference = None
        out = {}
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
                    priority=list(policy["tactics"].get("priority", [])),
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
                        model=ck(s).parts[-4],
                        arm=a,
                        tag=tag,
                        layout=v["seed"],
                        initial=v["initial_state_hash"],
                        gap=v["initial_gap"],
                        far=int(v["far"]),
                        role=v["vanguard"],
                        **x,
                    )
                    rows.append(row)
                    out[a][-1].append(row)

        def attr(k):
            return {a: np.array([[r[k] for r in team] for team in episodes]) for a, episodes in out.items()}

        wins = attr("win")
        joint = attr("joint")
        link = attr("link")
        for g in blocks:
            assert np.all(wins["base"][g] == wins["base"][g[0]])
        p, b = contrasts_p8(wins)
        if tag == "id":
            for k in ("noT", "noD", "neither"):
                b[k] = wins["11"] - wins[k]
            b["switch_interaction"] = wins["11"] - wins["noT"] - wins["noD"] + wins["neither"]
        strata = [np.arange(i, n, 4) for i in range(4)]
        opts = dict(columns=strata, seeds=blocks, seed=301108)

        def total(a, y):
            j = joint[a] >= 0
            l = link[a] >= 0
            assert not (j & ~l).any()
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
                link=int(l.sum()),
                joint=int(j.sum()),
                win_after_joint=int(y[j].sum()),
                win_without_joint=int(y[~j].sum()),
                link_win=int(y[l].sum()),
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
                    priority=len(x["tactics"].get("priority", [])),
                    priority_steps=sum(g["cue"] for g in x["ledger"]),
                    step=sum(g["steps"] for g in x["ledger"]),
                    games=sum(g["games"] for g in x["ledger"]),
                    dev_wins=sum(e["win"] for e in x["dev"]),
                )
            )
    write("episodes.csv", rows)
    write("programs.csv", programs)
    save(Z / "outcomes.json", result)

    # Also compute exact near/far strata breakdown & write REPORT.md
    id_rows = [r for r in rows if r["tag"] == "id"]
    def panel_arr(k):
        rr = sorted([r for r in id_rows if r["arm"] == k], key=lambda r: (r["seed"], r["layout"]))
        return np.array([int(r["win"]) for r in rr]).reshape(len(SEEDS), TEST)
    full = panel_arr("11")
    strata_data = {}
    groups = [np.arange(k, TEST, 4) for k in range(4)]
    for key_cmp in ("10", "01", "open", "ppo", "noD", "noT"):
        diff = full - panel_arr(key_cmp)
        balanced = {
            name: diff[:, np.concatenate([groups[j] for j in ids])]
            for name, ids in [("near", [0, 1]), ("far", [2, 3]), ("stalker", [0, 2]), ("zealot", [1, 3])]
        }
        original = {name: diff[:, gr] for name, gr in zip(["stalker_near", "zealot_near", "stalker_far", "zealot_far"], groups)}
        out_s = summarize(original, seeds=blocks, seed=301209)
        out_s.update(summarize(balanced, seeds=blocks, columns=[np.arange(20), np.arange(20, 40)], seed=301213))
        sector = np.where(np.arange(TEST) % 4 >= 2, 2, -2)
        out_s["far_minus_near"] = summarize(dict(gap=diff * sector[None, :]), columns=groups, seeds=blocks, seed=301220)["gap"]
        strata_data[key_cmp] = out_s
    save(Z / "strata.json", strata_data)

    # Call cost summary
    reqs = read(Z / "requests.json")
    in_tok = sum(r.get("usage", {}).get("input_tokens", 0) for r in reqs)
    out_tok = sum(r.get("usage", {}).get("output_tokens", 0) for r in reqs)
    rep_models = sorted({str(r.get("model_reported")) for r in reqs})
    save(Z / "costs.json", dict(calls=len(reqs), reported_models=rep_models, input_tokens=in_tok, output_tokens=out_tok))

    # Render concise Markdown report
    tid = result["id"]["totals"]
    tood = result["ood"]["totals"]
    pid = result["id"]["primary"]
    md = [
        "# BiCoSkill 第八轮 · SMACv2 (`gemini-4-neon-high`)",
        "",
        f"- **训练预算**：每路径每队 `18,432` 联合原生环境步（3 轮 × 12 批 × 512 步，比 P7 提升 50%），`DEV = 32`（每层 8 局）。",
        f"- **LLM 账本**：`{len(reqs)}` 次隔离零工具请求（返回模型 `{rep_models}`），输入 `{in_tok:,}` token / 输出 `{out_tok:,}` token。",
        f"- **四项核心改进**：`CTX_DIM=22`（局部几何 + 8 维 GRU 隐藏态）、逐层有符号 logit 画像 + 逐技能 `LOO`（`near/far` 配对净胜）、动态 `revise_gate`、`<=3` 技能/轮 & `<=4` 特征/技能紧凑约束 + `priority` 限幅 `[-0.85, +0.85]`。",
        "",
        "## 一、主表（自然分布 640 局 + 3s2z 迁移 320 局）",
        "",
        "| 组别 | 主面板胜局 / 640 (胜率) | near / 320 | far / 320 | 3s2z 迁移 / 320 (胜率) |",
        "|---|---:|---:|---:|---:|",
    ]
    for ak, lbl in [
        ("ppo", "全员 PPO"),
        ("base", "共享基座"),
        ("00", "00 保留首轮库"),
        ("01", "01 仅新增 D"),
        ("10", "10 仅重组 T"),
        ("open", "open 无中间反馈"),
        ("11", "**11 完整双向协同**"),
    ]:
        t = tid[ak]
        o = tood[ak]
        md.append(f"| {lbl} | {t['wins']}/640 ({t['pct']:.2f}%) | {t['near']} | {t['far']} | {o['wins']}/320 ({o['pct']:.2f}%) |")
    md += [
        "",
        "## 二、六项 Bonferroni 校正主比较（`11` 减对照，20,000 次双向配对重采样）",
        "",
        "| 估计量 | 差值 (pp) | 六项校正 95% CI | 正 / 负种子 |",
        "|---|---:|---:|---:|",
    ]
    for ck_k, lbl in [
        ("gain", "11 − 00 (两项合计)"),
        ("D_given_T", "11 − 10 (已有 T 再加 D)"),
        ("T_given_D", "11 − 01 (已有 D 再加 T)"),
        ("feedback", "11 − open (中间反馈价值)"),
        ("ppo", "11 − PPO"),
        ("interaction", "交互差 11−10−01+00"),
    ]:
        s_v = pid[ck_k]
        ci = s_v.get("ci95_adj", s_v.get("ci95"))
        md.append(f"| {lbl} | {s_v['pp']:+.2f} | [{ci[0]:+.2f}, {ci[1]:+.2f}] | {s_v.get('positive','?')} / {s_v.get('negative','?')} |")
    md += [
        "",
        "## 三、近远分层净收益与抵消复核（`11` 减对照，pp）",
        "",
        "| 对照 | `near` | `far` | `far − near` | `stalker_near` | `stalker_far` | `zealot_near` | `zealot_far` |",
        "|---|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for kc in ("10", "01", "open", "ppo", "noD", "noT"):
        st = strata_data[kc]
        md.append(
            f"| `{kc}` | {st['near']['pp']:+.2f} | {st['far']['pp']:+.2f} | {st['far_minus_near']['pp']:+.2f} | "
            f"{st['stalker_near']['pp']:+.2f} | {st['stalker_far']['pp']:+.2f} | "
            f"{st['zealot_near']['pp']:+.2f} | {st['zealot_far']['pp']:+.2f} |"
        )
    (Z / "REPORT.md").write_text("\n".join(md) + "\n", encoding="utf-8")
    print(result["id"]["primary"])
    print("complete", len(rows))


if __name__ == "__main__":
    run()
