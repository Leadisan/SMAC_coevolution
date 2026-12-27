"""Score four round-2 P9 branches. Usage: python score.py smac|craft [--recheck].

No simulator or framework is imported. Full scoring validates the held files and
lineage. The optional portable recheck needs only NumPy, paired.npz and
outcomes.json, and checks numerical results, not raw trajectory provenance.
"""
import argparse
import csv
import hashlib
import json
import os
from pathlib import Path
import re
import sys
from tempfile import TemporaryDirectory

if __name__ == "__main__":
    for key in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS"):
        os.environ[key] = "1"
import numpy as np

PAPER = Path(__file__).resolve().parents[1]
RUN = PAPER / "runs/p9_exchange"
P9 = PAPER / "runs/bicoskill_p9"
PLANS = PAPER / "reviews/20261227_bicoskill/exchange_plans.jsonl"
PLAN_HASH = "644c5e9091baeee635482e6afe842d3ab4bc5df5b734102a4469de8f880cf3d6"
ARMS = ("FF", "FO", "OF", "OO")
SOURCES = {"smac": ("8100", "8200", "8300"), "craft": ("18", "32")}
SEEDS = {"smac": range(31101, 31119), "craft": range(32101, 32113)}
N = {"smac": 80, "craft": 2048}
STEPS = {"smac": 6144, "craft": 55296}
RNG = {"smac": 311090, "craft": 321090}
FIRST = 29110000
PRIMARY = ("FF-FO", "FF-OF")
INTERACTION = "FF-FO-OF+OO"
LABELS = {"FF-FO": "固定反馈战术，替换新需求", "FF-OF": "固定反馈需求，替换战术",
          "FF-OO": "同时替换二者", "FO-OO": "固定起点需求，替换战术",
          "OF-OO": "固定起点战术，替换新需求", INTERACTION: "交互项"}


def require(condition, message):
    if not condition:
        raise ValueError(str(message))


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def read(path):
    return json.loads(path.read_text(encoding="utf-8"))


def save(path, obj):
    path.write_text(json.dumps(obj, ensure_ascii=False, indent=2, allow_nan=False) + "\n", encoding="utf-8")


def table(path, rows):
    with path.open("w", encoding="utf-8-sig", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def training_record(domain, plan, stage_hashes):
    """Both recycled checkpoints and both retrains must implement the frozen plan."""
    seed, arm = plan["seed"], plan["arm"]
    smac = domain == "smac"
    key, field, suffix = ("ck", "parent_model", ".pt") if smac else ("model", "origin", ".npz")
    src = P9 / domain / str(seed)
    node = plan["existing_node"] or arm
    d = src if arm in ("FF", "OO") else RUN / domain / str(seed)
    f = d / (node + ".json")
    record = read(f)
    require(node == {"FF": "112", "OO": "open2"}.get(arm, arm), f)
    if d == src:
        require(sha(f) == stage_hashes[f"{seed}/{node}"], f)
    require(sha(src / "init1.json") == stage_hashes[f"{seed}/init1"], f)
    require(record["parent"] == "init1" and
            record[field] == plan["parent_sha"] == sha(src / ("init1" + suffix)), f)
    for letter, kind in zip(arm, ("T", "D")):
        source = src / "plans" / ("joint2.json" if letter == "F" else "open2.json")
        require(plan[kind + "_plan_sha"] == sha(source), source)
    require(record["bank"] == plan["bank"] and record["tactics"] == plan["tactics"], f)
    require(record[key] == sha(d / (node + suffix)), f)
    batches = record["ledger"]
    require(sum(r["steps"] for r in batches) == plan["joint_steps"] == STEPS[domain], f)
    schedule = plan["schedule"]
    if smac:
        require(record["rng"] == schedule["rng"] == seed * 100 + 2, f)
        require(len(batches) == 12 and all(r["steps"] == 512 for r in batches), f)
        resets = record["training_resets"]
        require(resets and all(r["seed"] == schedule["first_layout"] + j
                               for j, r in enumerate(resets)), f)
    else:
        require([{k: r[k] for k in ["batch", "rng", "panel"]} for r in batches] == schedule, f)
        require(len(batches) == 3 and all(r["steps"] == 18432 for r in batches), f)
    return node, record, key, sha(f)


def craft_panel(base, old):
    """Regenerate geometry, excluding all actual P9 training draws and its old eval IDs."""
    sys.path[:0] = [str(PAPER.parent), str(PAPER / "p9/craft"), str(PAPER / "craft_p2"),
                    str(PAPER / "craft_coop")]
    from common4 import layouts
    ids = np.load(base / "test_ids.npy")
    require(ids.shape == (2048,) and len(np.unique(ids)) == 2048, "Craft panel count")
    pool = np.load(old / "train_ids.npy")
    require(np.isin(ids, pool).all() and not np.isin(ids, np.load(old / "eval_ids.npy")).any(),
            "Craft test outside eligible P9 pool")
    earlier_pool = np.load(PAPER / "runs/craft_coop_p8/train_ids.npy")
    used = np.concatenate([np.random.default_rng(k + s*100 + t).choice(p, 1024, replace=False)
                           for p, k, seeds in [(pool, 135000000, SEEDS["craft"]),
                                                (earlier_pool, 95000000, [30201, 30202])]
                           for s in seeds for t in range(41)])
    eligible = np.setdiff1d(pool, used)
    expected = np.random.default_rng(2911222701).choice(eligible, 2048, replace=False)
    require(np.array_equal(ids, expected), "Craft eligibility or selection mismatch")
    x = np.load(base / "test.npy")
    require(np.array_equal(x, layouts(ids, 2911222702)), "Craft geometry or ID mismatch")
    return x


def craft_record(f, report, panel):
    from checks import check_record
    from legal import legal_at
    require(sha(f) == report["sha"] and report["steps"] == 2048 * 18, f)
    states, actions = check_record(f, 2048, panel)
    require(np.take_along_axis(legal_at(states[:-1]), actions[..., None], -1).all(), f)
    wins = states[-1, :, 22]
    require(np.isin(wins, [0, 1]).all(), f)
    return states[0], wins, len(wins) * 18


def smac_record(f, report, seen):
    episodes = report["episodes"]
    require(len(episodes) == 80, f)
    initial, wins, steps = [], [], 0
    for j, e in enumerate(episodes):
        key = (f, j)
        require(e["seed"] == FIRST + j and not e["shift"] and e["far"] == (j % 4 >= 2)
                and e["vanguard"] == ("stalker" if j % 2 == 0 else "zealot"), key)
        h = e["initial_state_hash"]
        require(re.fullmatch("[a-f0-9]{64}", h) and h not in seen, key)
        trace = np.asarray(e["trace"], dtype=float)
        require(trace.ndim == 2 and trace.shape[1] == 20 and 0 < len(trace) <= 200, key)
        require(np.isfinite(trace).all() and trace[0, 0] == 5, key)
        act = trace[:, 7:12]
        require(((act >= 0) & (act <= 10) & (act == np.floor(act))).all(), key)
        require(np.all((act >= 6).sum(axis=1) == trace[:, 3]), key)
        require(e["win"] in (0, 1) and (not e["win"] or trace[-1, 19] == 5), key)
        initial.append(h)
        wins.append(e["win"])
        steps += len(trace)
    require(len(set(initial)) == len(episodes), f)
    return initial, wins, steps


def collect(domain):
    if not __debug__:
        raise RuntimeError("P9 trajectory validation requires Python without -O")
    sys.path.insert(0, str(PAPER.parent))
    from paper_coev.protocol import digest
    old, base = P9 / domain, RUN / domain
    sealed = read(old / "sealed.json")
    require(sha(PLANS) == PLAN_HASH, "Exchange manifest changed")
    raw = [json.loads(line) for line in PLANS.read_text().splitlines()]
    plans = {(r["seed"], r["arm"]): r for r in raw if r["domain"] == domain}
    require(len(plans) == len(SEEDS[domain]) * 4, "Exchange manifest incomplete")
    seen = set(sealed["train"] + sealed["dev"])
    if domain == "smac":
        for tag in ("id", "ood"):
            seen.update(e["initial_state_hash"] for e in
                        read(old / "held/31101" / tag / "11.json")["episodes"])
    else:
        panel = craft_panel(base, old)
        panel_sha = sha(base / "test.npy")
    ref, manifest, resets = None, {}, {}
    wins = {k: [] for k in ARMS}
    steps = {k: 0 for k in ARMS}
    for s in SEEDS[domain]:
        seal = base / str(s) / "frozen.json" if domain == "smac" else base / "sealed.json"
        frozen, stamp = read(seal), sha(seal)
        p9_key = "source" if domain == "smac" else "p9"
        require(frozen[p9_key] == sha(old / "sealed.json") and frozen["manifest"] == PLAN_HASH, seal)
        if domain == "smac":
            require((frozen["seed"], frozen["first"], frozen["count"]) == (s, FIRST, 80), seal)
        else:
            require(frozen["panels"]["id"] == panel_sha and frozen["ids"] == sha(base / "test_ids.npy"), seal)
        for arm in ARMS:
            node, rec, field, stage_hash = training_record(domain, plans[s, arm], sealed["stages"])
            f = base / "held" / str(s) / (arm + ".json")
            report = read(f)
            require((report["seed"], report["tag"], report["name"], report["k"]) ==
                    (s, "id", arm, node), f)
            require(report["stamp"] == stamp and report[field] == rec[field], f)
            require(report["cfg"] == digest([rec["bank"], rec["tactics"], node]), f)
            manifest[str(f.relative_to(base))] = sha(f)
            if domain == "smac":
                require(report["plan_hash"] == digest(plans[s, arm]), f)
                require(all(report[k] == v for k, v in frozen["branches"][arm].items()), f)
                require(report["episode_hash"] == digest(report["episodes"]), f)
                for e in rec["training_resets"]:
                    h = e["initial_state_hash"]
                    require(resets.setdefault(e["seed"], h) == h, f)
                    seen.add(h)
                initial, row, cost = smac_record(f, report, seen)
            else:
                require(stage_hash == frozen["stages"][f"{s}/{arm}"], f)
                require(report["panel"] == panel_sha, f)
                npz = f.with_suffix(".npz")
                initial, row, cost = craft_record(npz, report, panel)
                manifest[str(npz.relative_to(base))] = report["sha"]
            if ref is None:
                ref = initial
            require(report["steps"] == cost, f)
            require(np.array_equal(initial, ref), f"Unpaired opening in {f}")
            wins[arm].append(row)
            steps[arm] += cost
    return {arm: np.asarray(y, dtype=np.int16) for arm, y in wins.items()}, steps, manifest


def bootstrap(arr, domain):
    """Two-way pairs bootstrap. Resample whole training seeds and shared layouts."""
    p, m, n = arr.shape
    rng = np.random.default_rng(RNG[domain])
    def draw(size, splits):
        return np.hstack([rng.choice(g, (200, len(g)))
                          for g in (np.arange(i, size, splits) for i in range(splits))])
    matrix = arr.reshape(p * m, n).astype(float)
    blocks = []
    for _ in range(100):
        rows = draw(m, len(SOURCES[domain]))
        cols = draw(n, 4 if domain == "smac" else 1)
        offsets = cols + n * np.arange(200)[:, None]
        counts = np.bincount(offsets.ravel(), minlength=200*n).reshape(200, n)
        by_row = (counts @ matrix.T).reshape(200, p, m)
        blocks.append(np.take_along_axis(by_row, rows[:, None, :], axis=2).sum(2) * 100 / (m * n))
    return np.percentile(np.concatenate(blocks), [2.5, 97.5, 1.25, 98.75], axis=0).T.round(6)


def analyze(domain, wins):
    m, n = len(SEEDS[domain]), N[domain]
    for arm in ARMS:
        require(wins[arm].shape == (m, n) and np.isin(wins[arm], [0, 1]).all(), arm)
    ff, fo, of, oo = (wins[k].astype(np.int16) for k in ARMS)
    diffs = {"FF-FO": ff-fo, "FF-OF": ff-of, "FF-OO": ff-oo, "FO-OO": fo-oo,
             "OF-OO": of-oo, INTERACTION: ff-fo-of+oo}
    ci = bootstrap(np.stack(list(diffs.values())), domain)
    sources = SOURCES[domain]
    def pp(x):
        return round(100 * float(x.mean()), 6)
    totals, results = {}, {}
    for k, v in wins.items():
        totals[k] = dict(wins=int(v.sum()), n=m*n, pct=pp(v), by_seed=v.sum(axis=1).tolist())
    for (k, v), row in zip(diffs.items(), ci):
        delta = v.sum(axis=1)
        r = dict(pp=pp(v), ci95=row[:2].tolist(), positive=int((delta > 0).sum()),
                 tied=int((delta == 0).sum()), negative=int((delta < 0).sum()),
                 by_source={s: pp(v[i::len(sources)]) for i, s in enumerate(sources)})
        if k in PRIMARY:
            r["adjusted"] = row[2:].tolist()
        if k != INTERACTION:
            r.update(saved=int((v > 0).sum()), lost=int((v < 0).sum()))
        if domain == "smac":
            groups = ("stalker_near", "zealot_near", "stalker_far", "zealot_far")
            r["by_layout"] = {s: pp(v[:, i::4]) for i, s in enumerate(groups)}
        results[k] = r
    return dict(totals=totals, contrasts=results, bootstrap_seed=RNG[domain], resamples=20000)


def rows_for(domain, wins, results):
    total = results["totals"]
    summary = [dict(arm=a, n=total[a]["n"], wins=total[a]["wins"], pct=total[a]["pct"],
                    steps=results["eval_steps"][a]) for a in ARMS]
    seeds, rows = [], []
    for i, seed in enumerate(SEEDS[domain]):
        src = SOURCES[domain][i % len(SOURCES[domain])]
        x = {a: int(wins[a][i].sum()) for a in ARMS}
        delta = {k: x[k[:2]] - x[k[3:]] for k in LABELS if k != INTERACTION}
        delta[INTERACTION] = delta["FF-FO"] - delta["OF-OO"]
        seeds.append(dict(seed=seed, source=src, n=N[domain], **x, **delta))
    for k, r in results["contrasts"].items():
        lo, hi = r.get("adjusted", ["", ""])
        rows.append(dict(family="primary" if k in PRIMARY else "exploratory", contrast=k,
                         pp=r["pp"], ci_low=r["ci95"][0], ci_high=r["ci95"][1],
                         bonf_low=lo, bonf_high=hi, saved=r.get("saved", ""), lost=r.get("lost", ""),
                         positive=r["positive"], tied=r["tied"], negative=r["negative"],
                         **{f"source_{s}": z for s, z in r["by_source"].items()},
                         **r.get("by_layout", {})))
    return summary, seeds, rows


def markdown(domain, results):
    smac = domain == "smac"
    name = "SMACv2 神族先锋分离" if smac else "Craftax-Coop 三人制剑"
    unit = "胜率" if smac else "制剑成功率"
    m, n = len(SEEDS[domain]), N[domain]
    total, cs = results["totals"], results["contrasts"]
    lines = [f"# P9 第二轮战术与需求交叉交换　{name}", "",
             "第一位是战术 T 来源，第二位是新需求 D 来源。F 使用首轮结束后的反馈，O 只使用起点测量和已有方案。"
             "四组从同一队的首轮权重出发，继续全员 PPO，均允许战术调整和技能学习。"
             "FF、OO 复用 P9 第二轮权重，FO、OF 重新训练。四组在全新共同开局评估，均止于第二轮。", "",
             f"| 分支 | 成功局数 | {unit} | 测试联合步 |", "|---|---:|---:|---:|"]
    for a, r in total.items():
        lines.append(f'| {a} | {r["wins"]:,} / {r["n"]:,} | {r["pct"]:.2f}% | {results["eval_steps"][a]:,} |')
    for main in (True, False):
        lines += ["", "## 两项事先指定的主比较" if main else "## 探索性比较", "",
                  "| 比较 | 含义 | 差值，百分点 | " + ("校正区间" if main else "普通 95% 区间") +
                  " | 挽回 / 丢失 | 种子正 / 平 / 负 |", "|---|---|---:|---:|---:|---:|"]
        for k, r in cs.items():
            if (k in PRIMARY) != main:
                continue
            lo, hi = r["adjusted" if main else "ci95"]
            saved = f'{r["saved"]} / {r["lost"]}' if "saved" in r else "—"
            lines.append(f'| {k} | {LABELS[k]} | {r["pp"]:+.2f} | [{lo:+.2f}, {hi:+.2f}] | '
                         f'{saved} | {r["positive"]} / {r["tied"]} / {r["negative"]} |')
        if main:
            lines.append("")
            for k, target in zip(PRIMARY, ["新增训练需求", "战术部署"]):
                lo, hi = cs[k]["adjusted"]
                verdict = ("有正向增益" if lo > 0 else "表现更差" if hi < 0 else "增益方向仍有不确定性")
                lines.append(f"在另一项固定为反馈方案的条件下，使用中途证据生成的{target}{verdict}。")
    lines += ["", "交互项检验两类反馈更新联合使用时是否有超出相加的收益。它属于探索性分析。"
              "需求包含技能数量、动作特征、适用条件和塑形奖励，战术包含有界动作偏好。"
              "本次比较估计整份程序的条件价值，不能单独归因于语义选题或某条奖励。", "",
              "## 分层稳定性", "",
              "| " + ("历史底座" if smac else "矿工批次") +
              " | FF−FO | FF−OF | FF−OO | 交互项 |", "|---|---:|---:|---:|"]
    for src in SOURCES[domain]:
        lines.append(f"| {src} | " + " | ".join(f'{cs[k]["by_source"][src]:+.2f}'
                     for k in (*PRIMARY, "FF-OO", INTERACTION)) + " |")
    lines += ["", "表内为百分点，仅作描述。" + (
              "18 个微调种子来自 3 个历史底座，推断以这些底座为条件。布局按先锋兵种和远近分四层。"
              if smac else "12 个训练种子按矿工进度分两层，2,048 个共同布局整体抽样。"),
              "", f"每组 {m} 个训练种子和 {n:,} 个共同开局。种子在来源层内抽样，开局按对应分层抽样，"
              f"所有分支和比较共用每次抽样。双向配对重采样 20,000 次，随机种子 {RNG[domain]}。"
              "两项主比较在本环境用 Bonferroni 校正，家族错误率 5%，单项区间覆盖率 97.5%。",
              "", f"每条第二轮路径训练 {STEPS[domain]:,} 联合步。复用原有提案，新增 LLM 调用 0 次。"
              f"两条交叉分支已记录新增训练 {results['new_training_steps']:,} 联合步，"
              f"四组测试合计 {sum(results['eval_steps'].values()):,} 联合步。"
              "这里只统计完成的分支和测试，不含历史预训练、首轮和额外重试成本。", "",
              "[分支汇总](summary.csv) · [逐种子胜数与净差](seeds.csv) · [配对统计](contrasts.csv) · "
              "[结果明细](outcomes.json) · [配对矩阵](paired.npz) · [逐文件校验](held_manifest.json)", ""]
    return "\n".join(lines)


def run(domain):
    base = RUN / domain
    wins, steps, manifest = collect(domain)
    stats = analyze(domain, wins)
    results = dict(domain=domain, manifest=PLAN_HASH, eval_steps=steps,
                   new_training_steps=2 * len(SEEDS[domain]) * STEPS[domain], **stats)
    summary, seeds, contrasts = rows_for(domain, wins, results)
    with TemporaryDirectory(dir=base, prefix=".score-") as tmp:
        out = Path(tmp)
        table(out / "summary.csv", summary)
        table(out / "seeds.csv", seeds)
        table(out / "contrasts.csv", contrasts)
        np.savez_compressed(out / "paired.npz", **wins)
        results["paired_sha"] = sha(out / "paired.npz")
        save(out / "held_manifest.json", manifest)
        save(out / "outcomes.json", results)
        for f in out.iterdir():
            f.replace(base / f.name)
        report = markdown(domain, results)
        f = out / "REPORT.md"
        f.write_text(report, encoding="utf-8")
        f.replace(base / f.name)
    print(report)


def recheck(domain):
    base = RUN / domain
    expected = read(base / "outcomes.json")
    require(sha(base / "paired.npz") == expected["paired_sha"], "Pair matrix hash mismatch")
    with np.load(base / "paired.npz") as z:
        wins = {k: z[k] for k in ARMS}
    for k, v in analyze(domain, wins).items():
        require(v == expected[k], f"Stored {k} does not reproduce")
    print("Paired counts and intervals reproduced", domain, len(SEEDS[domain]), N[domain])


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("domain", choices=SEEDS)
    parser.add_argument("--recheck", action="store_true")
    args = parser.parse_args()
    (recheck if args.recheck else run)(args.domain)
