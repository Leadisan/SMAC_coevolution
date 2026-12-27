"""Frozen-library protocol. Default command only verifies local inputs, never runs jobs."""

from __future__ import annotations

import argparse
import fcntl
import json
import os
import random
import time
from collections import Counter
from contextlib import contextmanager
from dataclasses import asdict
from pathlib import Path

import torch

from paper_coev.coev_v41.networks_v41 import load_v41_model
from paper_coev.protocol import digest, save_json, validate_panel

from . import blind_cards as bc
from . import llm_driver as cli
from .coordinator_v5 import CONTEXTS, GENERAL, OPTIONS, CoordinatorV5, fixed_plan
from .ledger_env import COLUMNS, LedgerEnv, read_journal
from .protocol_v5 import (
    PANEL_SIZES,
    RUNS,
    Exclusions,
    audit_evaluation,
    compare,
    freeze_panels,
    information_gate,
    inputs,
    sha,
)

PRIMARY = dict(gru="reset", rally_mode="clipped_west", gate_mode="clipped_west")
P0 = {
    "aligned": PRIMARY,
    "shadow": dict(PRIMARY, gru="shadow"),
    "centroid_fixed_gate": dict(PRIMARY, rally_mode="team_centroid"),
    "centroid": dict(PRIMARY, rally_mode="team_centroid", gate_mode="team_centroid"),
}


def read(path):
    return json.loads(path.read_text())


def stable(path, value, verify=False):
    """Never overwrite a previous protocol, output or decision."""
    if path.exists():
        if read(path) != json.loads(json.dumps(value, allow_nan=False)):
            raise RuntimeError(f"artifact changed: {path}")
    elif verify:
        raise FileNotFoundError(path)
    else:
        save_json(path, value)


def load_models(weights, device):
    models = {}
    for sid, info in weights.items():
        path = Path(info["path"])
        if sha(path) != info["sha256"]:
            raise RuntimeError(f"checkpoint changed: {path}")
        model, _ = load_v41_model(path, device)
        models[sid] = model.eval().requires_grad_(False)
    return models


def p0_report(probes):
    base = probes["aligned"]
    contrasts = {label: compare(base, result) for label, result in probes.items() if label != "aligned"}
    transitions = 0
    for x, y in zip(base["episodes"], probes["shadow"]["episodes"], strict=True):
        a, b = x["planner_telemetry"], y["planner_telemetry"]
        if a["prefix_sha256"] != b["prefix_sha256"] or a["option_result"] != b["option_result"]:
            raise RuntimeError("GRU probe changed the opening prefix")
        transitions += bool(a["handovers"])
    if not transitions:
        raise RuntimeError("no real handover observed")
    geometry = {}
    for name, result in probes.items():
        items = {}
        for layout in ("compact", "spread"):
            rows = [e for e in result["episodes"] if e["opening_regime"]["spawn_layout"] == layout]
            ts = [e["planner_telemetry"] for e in rows]
            items[layout] = dict(
                n=len(ts),
                wins=sum(e["won"] for e in rows),
                already_ready=sum(t["already_ready"] for t in ts),
                eligible=sum(t["eligible"] for t in ts),
                triggered=sum(bool(t["option_result"]) for t in ts),
                prefix_steps=sum(t["skill_beats"].get("regroup", 0) for t in ts),
            )
        geometry[name] = items
    return dict(
        paired=contrasts,
        geometry=geometry,
        matched_gru_handovers=transitions,
        primary_precommitted=PRIMARY,
        gate="pass",
    )


def _manifest(args, frozen, history):
    return dict(
        protocol="V5.P01.1",
        **frozen,
        history=history.files,
        seed=args.seed,
        n_envs=args.n_envs,
        device=args.device,
        model=args.model,
        backend=args.backend,
        repeats=args.repeats,
        torch=str(torch.__version__),
        panel_sizes=PANEL_SIZES,
        contexts=CONTEXTS,
        options=OPTIONS,
        p0=P0,
        primary=PRIMARY,
        arms=bc.ARMS,
        probe_grid=bc.PROBES,
        pseudocount=bc.PSEUDO_COUNT,
        decision_rule="sample 0 Holm<0.05 vs prior and both permutations; "
        "net and joint changes positive in every repeat",
        non_language="compare global (4), shrink, best of 6 probes and adapted V4.1 separately",
        trained_steps=0,
        D=None,
        selection_only=True,
    )


class Experiment:
    def __init__(self, args, root, frozen):
        self.args, self.root, self.frozen = args, root, frozen
        self.verify = args.verify
        self.weights = {k: v["sha256"] for k, v in frozen["K"].items()}
        self.models = None
        self.totals = dict.fromkeys(COLUMNS, 0)
        self.starts = {}
        self.games = 0
        self.usage = []

    def save(self, path, value):
        stable(self.root / path, value, self.verify)

    def milestone(self, label, p, c):
        # Only completed evaluations can advance the ledger. No training contract in P0/P1.
        self.save(
            f"snapshots/{label}.json",
            dict(K=self.frozen["K"], C=c, P=p, D=None, steps=self.totals, games=self.games),
        )

    @contextmanager
    def workers(self, label):
        path = self.root / "native" / label
        if self.verify or path.exists():
            raise RuntimeError(f"missing receipt or interrupted worker stage: {label}")
        vec = LedgerEnv(self.args.n_envs, path, self.args.seed)
        try:
            yield vec
        finally:
            vec.close()
        if any(p.returncode != 0 for p in vec.procs):
            raise RuntimeError("SC2 worker exited abnormally")

    def reconcile(self, label, expected):
        logs = sorted((self.root / "native" / label).glob("*.steps"))
        if len(logs) != self.args.n_envs:
            raise RuntimeError("worker journal missing")
        counts = Counter()
        for path in logs:
            counts.update(read_journal(path))
        if counts != Counter(expected):
            raise RuntimeError(f"native receipts do not match {label}")

    def prepare(self):
        history = Exclusions.historical(self.root)
        # The active run is explicitly excluded from the historical panel inventory.
        self.save("protocol.json", _manifest(self.args, self.frozen, history))
        panel_file = self.root / "frozen_panels.json"
        if not panel_file.exists():
            with self.workers("screen") as vec:
                panels, screening = freeze_panels(vec, self.args.seed, history)
            self.save("frozen_panels.json", dict(panels=panels, screening=screening))
        else:
            data = read(panel_file)
            panels, screening = data["panels"], data["screening"]
            for name, n in PANEL_SIZES.items():
                panel = validate_panel(panels[name])
                if panel["suite"] != name or len(panel["cases"]) != n:
                    raise ValueError("unexpected split")
                for case in panel["cases"]:
                    history.add(case)
        for name in ("p0_24", "dev_measure_120"):
            accepted = [x for x in screening[name] if x["accepted"]]
            quota = PANEL_SIZES[name] // 2
            if Counter(x["layout"] for x in accepted) != Counter(compact=quota, spread=quota) or [
                x["case_id"] for x in accepted
            ] != [c["case_id"] for c in panels[name]["cases"]]:
                raise ValueError("invalid opening strata")
        self.reconcile("screen", {})
        self.save(
            "split_hashes.json",
            dict(file=sha(panel_file), panels={k: v["sha256"] for k, v in panels.items()}),
        )
        self.panels, self.screening = panels, screening
        self.milestone("00_frozen", None, None)

    def evaluate(self, label, split, plan, semantics, vec):
        panel = self.panels[split]
        path = self.root / "evals" / f"{label}.json"
        if vec is None:
            data = read(path)
        else:
            if self.models is None:
                self.models = load_models(self.frozen["K"], torch.device(self.args.device))
            runner = CoordinatorV5(
                self.models, self.weights, plan, self.args.n_envs, self.args.device, **semantics
            )
            print(f"{label}  {len(panel['cases'])} games", flush=True)
            data = vec.evaluate_panel(panel, runner)
        current = audit_evaluation(panel, data, plan, self.weights, semantics, self.screening.get(split))
        for other, starts in self.starts.items():
            if (other == split and starts != current) or (other != split and starts & current):
                raise RuntimeError("initial-state mismatch within or overlap across panels")
        self.starts[split] = current
        if vec is not None:
            self.save(path, data)
        self.games += data["n"]
        self.totals["dev_eval"] += data["steps"]["dev_eval"]
        return data

    def suite(self, stage, split, requests, card_hash=None):
        """Reuse only a complete, verified stage. Never reconstruct a mid-game decision."""
        receipt = self.root / f"{stage}_complete.json"
        outputs, keys, files = {}, {}, {}
        start = self.totals["dev_eval"]
        before = self.games

        def execute(vec):
            for label, (plan, semantics) in requests.items():
                key = digest([asdict(plan), semantics])
                if key not in keys:
                    keys[key] = label
                    outputs[label] = self.evaluate(label, split, plan, semantics, vec)
                    files[label] = sha(self.root / "evals" / f"{label}.json")
                    self.milestone(
                        "eval_" + label, dict(routes=asdict(plan), semantics=semantics), card_hash
                    )
                else:
                    outputs[label] = outputs[keys[key]]

        if receipt.exists():
            execute(None)
        else:
            with self.workers(stage) as vec:
                execute(vec)
        steps = self.totals["dev_eval"] - start
        self.reconcile(stage, {"dev_eval": steps})
        item = dict(
            games=self.games - before,
            native_steps=steps,
            file_sha256=files,
            evaluated_as={k: keys[digest([asdict(p), s])] for k, (p, s) in requests.items()},
        )
        self.save(receipt, item)
        return outputs

    def inference(self, label, prompt, schema):
        out = self.root / "calls" / label
        # A prior failed request remains on disk. Never replace a successful response.
        attempts = sorted(out.glob("attempt_*"))
        for attempt in attempts:
            result = read(attempt / "result.json")
            if (attempt / "prompt.txt").read_text() != prompt or read(attempt / "schema.json") != schema:
                raise RuntimeError("request changed after freezing")
            if result["status"] == "complete":
                if attempt != attempts[-1]:
                    raise RuntimeError("duplicate sampling after success")
                self.usage.append(result)
                return replay(attempt, self.args, prompt, schema)
            if result["status"] != "failed":
                raise RuntimeError("unfinished CLI request")
            self.usage.append(result)
        if self.verify:
            raise RuntimeError(f"missing completed inference: {label}")
        attempt = out / f"attempt_{len(attempts):04d}"
        print(f"LLM  {label}", flush=True)
        cli.request(prompt, schema, attempt, provider=self.args.backend, model=self.args.model)
        self.usage.append(read(attempt / "result.json"))
        return replay(attempt, self.args, prompt, schema)

    def make_plans(self, probes):
        rows = bc.paired_rows(probes)
        plans, cards, sources = {}, {}, {}
        threshold, evidence = bc.v41_reference(probes)
        self.save("v41_reference.json", evidence)
        plans["v41"] = threshold
        # Strong additional control with access to the hand-coded spread gate.
        best = max(bc.PROBES, key=lambda k: probes[k]["wins"])
        plans["probe_best6"] = fixed_plan(*best)
        for i in range(self.args.repeats):
            book = bc.Codebook.make(self.args.seed + 50000 + i)
            details, order = bc.interventions(rows, book, self.args.seed + 60000 + 2 * i)
            key = f"cards/{i}.json"
            self.save(key, dict(book=asdict(book), cards=details, permutations=order))
            cards[i] = sha(self.root / key)
            if i == 0:
                plans.update(bc.selectors(details["measured"], book))
            arms = list(bc.ARMS)
            random.Random(self.args.seed + i).shuffle(arms)
            self.save(f"call_order/{i}.json", arms)
            for arm in arms:
                label = f"{arm}_{i}"
                proposal = self.inference(label, bc.prompt(book, details[arm]), book.schema())
                last = self.usage[-1]
                if not last["conversation_id"] or any(
                    previous.get("conversation_id") == last["conversation_id"]
                    for previous in self.usage[:-1]
                ):
                    raise RuntimeError("missing or reused model conversation")
                plans[label] = book.decode(proposal)
                sources[label] = dict(
                    card=digest(details[arm]),
                    response=digest(proposal),
                    plan=plans[label].key,
                    events=last["events_sha256"],
                    prompt=last["prompt_sha256"],
                )
        if len({x["version"] for x in self.usage if x["status"] == "complete"}) != 1:
            raise RuntimeError("CLI version changed during the comparison")
        frozen = dict(plans={k: asdict(p) for k, p in plans.items()}, provenance=sources)
        self.save("frozen_plans.json", frozen)
        self.milestone("02_decisions", frozen, cards)
        return plans, cards

    def run(self):
        self.prepare()
        p0 = self.suite("p0", "p0_24", {k: (fixed_plan("all", GENERAL), v) for k, v in P0.items()})
        self.save("p0_audit.json", p0_report(p0))
        if self.args.through == "p0":
            return
        requests = {f"{g}_{s}": (fixed_plan(g, s), PRIMARY) for g, s in bc.PROBES}
        matrix = self.suite("measure", "dev_measure_120", requests)
        probes = {(g, s): matrix[f"{g}_{s}"] for g, s in bc.PROBES}
        rows = bc.paired_rows(probes)
        if len(rows) != 120 or sum(x["n"] for x in matrix.values()) != 720:
            raise RuntimeError("incomplete measurement design")
        self.milestone("01_measure", {k: p.key for k, (p, _) in requests.items()}, digest(rows))
        if self.args.through == "measure":
            return
        plans, cards = self.make_plans(probes)
        if self.args.through == "plans":
            return
        results = self.suite(
            "select", "dev_select_200", {k: (v, PRIMARY) for k, v in plans.items()}, cards
        )
        gate = information_gate(results, self.args.repeats)
        if inputs() != self.frozen:
            raise RuntimeError("source or checkpoint changed during evaluation")
        report = dict(
            steps=self.totals,
            unique_games=self.games,
            calls=len(self.usage),
            failed_attempts=sum(x["status"] != "complete" for x in self.usage),
            unknown_usage=sum(not x.get("usage") for x in self.usage),
            known_tokens={
                k: sum((x.get("usage") or {}).get(k, 0) for x in self.usage)
                for k in ("input_tokens", "output_tokens")
            },
            selection={k: {m: v[m] for m in ("wins", "n", "ci95")} for k, v in results.items()},
            **gate,
        )
        self.save("audit.json", report)
        self.write_report(report)

    def write_report(self, report):
        lines = [
            "# BiCoSkill V5 开发集审计",
            "",
            f"冻结 V4.1 单种子技能库。实跑 {self.games} 局，共 {self.totals['dev_eval']} 个开发环境步。"
            "本次没有训练或独立测试。相同可执行计划共用一份完整实跑记录。",
            "",
            f"模型请求标识为 {self.args.model}。共 {report['calls']} 次尝试，"
            f"失败 {report['failed_attempts']} 次，用量未知 {report['unknown_usage']} 次。",
            "",
            "| 计划 | 胜局 | Wilson 95% 区间 |",
            "|---|---:|---:|",
        ]
        for k, v in sorted(report["selection"].items()):
            a, b = v["ci95"]
            lines.append(f"| {k} | {v['wins']}/{v['n']} | {a:.1%}–{b:.1%} |")
        lines += [
            "",
            "第一轮实测卡相对各对照的配对结果如下。",
            "",
            "| 对照 | 救回 | 丢掉 | 净差 pp | 同局调度及动作均变化 | 双侧 p | Holm p |",
            "|---|---:|---:|---:|---:|---:|---:|",
        ]
        for name, value in {**report["contrasts"][0], **report["non_language"]}.items():
            adj = f"{value['p_holm']:.4g}" if "p_holm" in value else "—"
            lines.append(
                f"| {name} | {value['saved']} | {value['lost']} | {value['delta_pp']:+.1f} | "
                f"{value['jointly_changed']} | {value['p_value']:.4g} | {adj} |"
            )
        lines += [
            "",
            f"反馈门控{'通过' if report['feedback_gate'] else '未通过'}。"
            f"首轮实测卡{'领先' if report['same_information_lead'] else '未同时领先'}全局和收缩选择器。"
            "其他采样只检验方向。V4.1 对照采用本轮任务数据重新估计阈值输入。"
            "结论限于已冻结的技能库和匿名开局调度，不能推断奖励演化或跨训练种子优势。",
            "",
            "[P0 对照](p0_audit.json) · [完整审计](audit.json) · [计划来源](frozen_plans.json)",
        ]
        path = self.root / "REPORT.md"
        text = "\n".join(lines) + "\n"
        if path.exists() or self.verify:
            if path.read_text() != text:
                raise RuntimeError("report does not match artifacts")
        else:
            path.write_text(text)


def replay(attempt, args, prompt, schema):
    import hashlib

    receipt = read(attempt / "result.json")
    request = read(attempt / "request.json")
    if (
        request.get("status") != "started"
        or any(v != receipt.get(k) for k, v in request.items() if k != "status")
        or (attempt / "prompt.txt").read_text() != prompt
        or read(attempt / "schema.json") != schema
    ):
        raise RuntimeError("request and completion do not match")
    path = attempt / "events.jsonl"
    if (
        receipt["provider"] != args.backend
        or receipt["model_requested"] != args.model
        or receipt["status"] != "complete"
        or receipt["returncode"] != 0
        or receipt["schema_sha256"] != digest(schema)
        or sha(path) != receipt["events_sha256"]
        or receipt["prompt_sha256"] != hashlib.sha256(prompt.encode()).hexdigest()
    ):
        raise RuntimeError("request provenance failed")
    audit = cli.EventAudit(args.backend, args.model, receipt["cwd"], schema)
    for line in path.read_bytes().splitlines():
        audit.feed(cli.parse_json(line))
    output = audit.result()
    if (
        digest(output) != receipt["response_sha256"]
        or output != read(attempt / "response.json")
        or audit.usage != receipt["usage"]
        or audit.reported != receipt["model_reported"]
        or audit.session != receipt["conversation_id"]
    ):
        raise RuntimeError("raw response replay mismatch")
    return output


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--run", default="bicoskill_v5_p01_s1213")
    p.add_argument("--n-envs", type=int, default=8)
    p.add_argument("--seed", type=int, default=12130000)
    p.add_argument("--device", choices=("cpu", "cuda"), default="cpu")
    p.add_argument("--backend", choices=tuple(cli.MODELS), default="agy")
    p.add_argument("--model")
    p.add_argument("--through", choices=("p0", "measure", "plans", "select"), default="select")
    p.add_argument("--repeats", type=int, default=2)
    modes = p.add_mutually_exclusive_group()
    modes.add_argument(
        "--execute", action="store_true", help="create a new run and execute up to --through"
    )
    modes.add_argument(
        "--resume", action="store_true", help="resume sealed stages only, retry failed CLI attempts"
    )
    modes.add_argument(
        "--verify", action="store_true", help="offline replay only, never spawn a worker or model"
    )
    args = p.parse_args()
    if not (1 <= args.n_envs <= 24 and args.repeats >= 2 and 0 <= args.seed < 2**31 - 100000):
        p.error("require 1..24 workers, at least two repeats, and valid seeds")
    if Path(args.run).name != args.run or not args.run.startswith("bicoskill_v5_"):
        p.error("give a single bicoskill_v5_... directory name")
    args.model = args.model or cli.MODELS[args.backend]
    torch.set_num_threads(1)
    frozen = inputs()
    if not (args.execute or args.resume or args.verify):
        print(
            json.dumps(
                dict(
                    mode="preflight",
                    weights=frozen["K"],
                    historical_files=len(Exclusions.historical().files),
                    planned_calls=5 * args.repeats,
                    primary=PRIMARY,
                ),
                indent=2,
            )
        )
        return
    root = RUNS / args.run
    if root.is_symlink():
        raise RuntimeError("refusing symlink run root")
    os.umask(0o077)
    if args.execute:
        root.mkdir(mode=0o700, exist_ok=False)
    elif not (root / "protocol.json").is_file():
        raise FileNotFoundError("no frozen protocol to resume or verify")
    start = time.monotonic()
    with (root / ".lock").open("rb" if args.verify else "ab") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        run = Experiment(args, root, frozen)
        run.run()
        print(
            json.dumps(
                dict(
                    through=args.through,
                    offline=args.verify,
                    totals=run.totals,
                    games=run.games,
                    path=str(root),
                    seconds=time.monotonic() - start,
                )
            )
        )


if __name__ == "__main__":
    main()
