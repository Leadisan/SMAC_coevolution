"""Read-only V3 artifact audit. No training, simulator or model deserialization.

Run from any directory with Python >= 3.9. Only audit.json beside this file is written.
"""
from collections import Counter, defaultdict
from datetime import datetime
import hashlib
import json
import math
from pathlib import Path
import pickletools
import sys
from zoneinfo import ZoneInfo

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT))
from paper_coev.protocol import assert_paired

RUN = ROOT / "paper_coev/runs/bicoskill_v3_main_s101"
HASHES = {}


def read_text(path):
    path = Path(path)
    raw = path.read_bytes()
    HASHES[str(path.relative_to(ROOT))] = hashlib.sha256(raw).hexdigest()
    return raw.decode("utf-8")


def read_json(path):
    return json.loads(read_text(path))


def checked_eval(path):
    data = read_json(path)
    outcomes = [int(ep["won"]) for ep in data["episodes"]]
    assert all(x in (0, 1) for x in outcomes)
    assert outcomes == data["outcomes"]
    assert len(outcomes) == data["n"]
    assert sum(outcomes) == data["wins"]
    assert abs(sum(outcomes) / len(outcomes) - data["win_rate"]) < 1e-4
    return data


def compare(base, full):
    assert_paired(base, full)
    assert base["panel_sha256"] == full["panel_sha256"]
    saved = sum(x["won"] == 0 and y["won"] == 1 for x, y in zip(base["episodes"], full["episodes"]))
    lost = sum(x["won"] == 1 and y["won"] == 0 for x, y in zip(base["episodes"], full["episodes"]))
    discordant = saved + lost
    p = min(1.0, 2 * sum(math.comb(discordant, k) for k in range(min(saved, lost) + 1)) / 2**discordant)
    return dict(paired=True, n=full["n"], saved=saved, lost=lost, net=saved-lost,
                delta_win_rate=(saved-lost)/full["n"], exact_mcnemar_p=p)


def telemetry(data):
    beats = Counter()
    reasons = defaultdict(lambda: {"n": 0, "wins": 0})
    for ep in data["episodes"]:
        t = ep.get("planner_telemetry", {})
        beats.update(t.get("skill_beats", {}))
        reason = t.get("regroup_reason") or "no_regroup"
        reasons[reason]["n"] += 1
        reasons[reason]["wins"] += int(ep["won"])
    return dict(skill_beats=dict(beats), regroup_end_reason=dict(reasons),
                note="Reason-conditioned win rates are observational, not causal effects.")


def main():
    state = read_json(RUN / "pipeline_state.json")
    datasets = {method: {panel: checked_eval(path) for panel, path in panels.items()}
                for method, panels in state["main_table"].items()}
    rows, pairs = {}, {}
    for method, panels in datasets.items():
        rows[method] = {panel: {k: data[k] for k in ("n", "wins", "win_rate", "ci95")}
                        for panel, data in panels.items()}
        if method == "bicoskill_full":
            continue
        pairs[method] = {panel: compare(data, datasets["bicoskill_full"][panel])
                         for panel, data in panels.items() if panel in datasets["bicoskill_full"]}

    # Illustrative multiplicity sensitivity, NOT a prospectively declared test family.
    keys = ["eureka_prior", "bicoskill_stale", "bicoskill_no_regroup"]
    ordered = sorted((pairs[k]["test_in_dist_200"]["exact_mcnemar_p"], k) for k in keys)
    corrected, running = {}, 0.0
    for i, (p, key) in enumerate(ordered):
        running = max(running, min(1.0, p * (len(ordered) - i)))
        corrected[key] = running

    a = datasets["bicoskill_p0_kfinal"]["test_in_dist_200"]
    b = datasets["bicoskill_no_regroup"]["test_in_dist_200"]
    assert_paired(a, b)
    grouped = defaultdict(list)
    for row in state["round_matrix"]:
        grouped[row["test_eval"]].append(row["stage"])

    dma = RUN / "external_baselines/dmawm_s101"
    config = read_json(dma / "configuration.json")
    latest = read_text(dma / "ckpt/latest").strip()
    step_path = dma / "ckpt" / latest / "step.pkl"
    raw = step_path.read_bytes()
    HASHES[str(step_path.relative_to(ROOT))] = hashlib.sha256(raw).hexdigest()
    ops = list(pickletools.genops(raw))
    # This checkpoint stores a scalar integer. Reject any executable pickle opcode.
    allowed = {"PROTO", "FRAME", "BININT", "BININT1", "BININT2", "INT", "LONG", "LONG1", "LONG4", "STOP"}
    assert all(op.name in allowed for op, arg, pos in ops)
    numbers = [arg for op, arg, pos in ops if op.name not in {"PROTO", "FRAME", "STOP"}]
    assert len(numbers) == 1 and isinstance(numbers[0], int)
    metrics = [json.loads(line) for line in read_text(dma / "training_metrics.jsonl").splitlines() if line.strip()]
    eval_log = read_text(RUN / "external_baselines/dmawm_eval_test_in_dist_200.log")
    load_lines = [line for line in eval_log.splitlines() if "Loading checkpoint:" in line]
    assert len(load_lines) == 1 and latest in load_lines[0]

    code_files = ["paper_coev/coev_options/run_overnight_main.py", "paper_coev/coev_options/reeval_fixed_planner.py",
                  "paper_coev/coev_options/planner.py", "paper_coev/coev_options/options.py",
                  "paper_coev/coev_options/models.py", "paper_coev/networks.py", "paper_coev/protocol.py",
                  "baselines/launch_recent.py", "baselines/eval_official_on_panel.py",
                  "baselines/repos/dmawm/elements/checkpoint.py", "baselines/BENCHMARK_PROTOCOL.md"]
    for name in code_files:
        read_text(ROOT / name)
    card = read_json(RUN / "cards/card_r1_grounded.json")
    grounded = read_json(RUN / "cards/planner_P_final_grounded_v2.json")
    stale = read_json(RUN / "cards/planner_P_final_stale_v2.json")
    ledger = state["budget_ledger"]
    inactive_steps = ledger["r3_specialist_steps"] + ledger["r4_ranged_steps"]
    result = dict(
        audited_at=datetime.now(ZoneInfo("Asia/Shanghai")).isoformat(),
        scope="Saved artifacts and source inspection; no new SC2 evaluation or training.",
        main_table=rows,
        full_vs_controls=pairs,
        checked_paired_panels=sum(len(v) for v in pairs.values()),
        illustrative_three_contrast_holm=corrected,
        holm_note="Post-hoc sensitivity only, not a prespecified confirmatory family.",
        p0_and_no_regroup=dict(outcomes_identical=a["outcomes"] == b["outcomes"],
                               identical_episode_fields=[k for k in ("ep_len", "ep_return", "diag", "bd")
                                  if all(x.get(k) == y.get(k) for x, y in zip(a["episodes"], b["episodes"]))],
                               action_sequences_not_saved_or_checked=True),
        reused_round_eval_paths={p: names for p, names in grouped.items() if len(names) > 1},
        full_telemetry={p: telemetry(d) for p, d in datasets["bicoskill_full"].items()},
        full_dev_breakdown={k: datasets["bicoskill_full"]["dev_200"][k] for k in ("by_regime", "by_melee", "by_rare")},
        regroup_qd_summary=card["regroup_qd_summary"],
        grounded_planner=grounded,
        stale_planner=stale,
        budget_ledger=ledger,
        rounds_3_4_steps=inactive_steps,
        rounds_3_4_fraction=inactive_steps/ledger["grand_total_real_steps"],
        dmawm=dict(requested_steps=config["train"]["num_env_steps"],
                   checkpoint_step_counter=numbers[0], latest_checkpoint=latest,
                   eval_load_log=load_lines[0], last_logged_steps=metrics[-1]["real_env_steps"],
                   metric_records=len(metrics), training_exit_exists=(dma / "training_exit.json").exists(),
                   reported_status=state["external_baselines_status"]["dmawm"],
                   completion_supported=False),
        input_sha256=HASHES,
    )
    # Detect source changes during this short audit instead of silently mixing versions.
    assert all(hashlib.sha256((ROOT / p).read_bytes()).hexdigest() == h for p, h in HASHES.items())
    output = Path(__file__).with_name("audit.json")
    output.write_text(json.dumps(result, ensure_ascii=False, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    print(json.dumps(dict(output=str(output), checked_paired_panels=result["checked_paired_panels"],
                          dmawm=result["dmawm"], holm=corrected,
                          p0_and_no_regroup=result["p0_and_no_regroup"]), ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
