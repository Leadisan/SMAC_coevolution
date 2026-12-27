"""Post-V5.3 matched continuation. Preserve the published study and all old panels."""
import json
import time
import argparse
from pathlib import Path
import torch
from paper_coev.coev_v53 import study_v53 as old
from paper_coev.coev_v53.study_v53 import (
    CELLS, ROUNDS, LedgerEnv, Exclusions, digest, read, save_json, sha, require,
    assert_paired, validate_panel, TreeGuidedCombatEnv, train_v41_ppo,
)

DIR = old.RUNS / "v53r_shared5_s1540"
PROTOCOL = dict(
    name="V5.3R shared generalist through R5, mixed refinement R6 and R7",
    scope="Prospective evaluation of a post-V5.3 change. One common parent and one training seed.",
    source=str(old.DIR), common="fixed v5", shared_steps=712136, total_steps=1007048,
    interventions="Last two rounds only. Always continue latest. 4 or 8 focus workers, remaining natural. No incumbent guarantee.",
    rounds={r: ROUNDS[r] for r in (6,7)}, model=old.MODEL,
    development="Same 200 openings as original development. Only v5..current are eligible. No blind outcomes supplied.",
    route="Same frozen LLM and selection prompt for both libraries, v5..v7 only. After R6, guided route informs R7.",
    primary=["fixed_latest","fixed_route","guided_latest"],
    outcome="guided_route minus comparator on 300 new in-distribution 5v5 starts, exact paired McNemar, two-sided Holm over three.",
    other="Interaction and subgroup analyses exploratory. Match action traces when reusing identical model and case.",
    rules="No retraining, rerouting, or plan selection on test results. Retain null and negative contrasts.",
)


def checkpoint(arm, r):
    if arm == "fixed" or r <= 5:
        return old.controller_path("fixed", r)
    return old.controller_path("guided", r, DIR)


def dev_path(arm, r):
    if arm == "fixed" or r <= 5:
        return old.dev_eval_path("fixed", r)
    return old.dev_eval_path("guided", r, DIR)


def base_inputs():
    old.verify_study()
    files = [Path(__file__), old.DIR/"test_lock.json", old.DIR/"panels/dev_200.json"]
    for r in range(2, 8):
        p = checkpoint("fixed", r)
        receipt = p.parent/"receipt.json"
        rec = read(receipt)
        require(rec["final"] == sha(p) and rec["init_sha"] == sha(checkpoint("fixed", r-1)), "fixed lineage")
        require(rec["ledger"]["combat"] == sum(rec["ledger"].values()) == old.ROUND_STEPS, "fixed steps")
        require(rec["choice"]["domain"] == "all" and rec["seed"] == ROUNDS[r]["seed"], "fixed schedule")
        files += [p, receipt, dev_path("fixed", r)]
    return {str(f):sha(f) for f in files}


def prepare():
    p = DIR/"protocol.json"
    x = base_inputs()
    if not p.exists():
        require(not DIR.exists(), "partial study directory")
        ex = Exclusions.historical()
        hist = dict(ex.files)
        panel = old.build_fresh_panel(ex, "v53r_shared5_test_300", 15450000, 300)
        save_json(DIR/"panels/test_300.json", panel)
        save_json(p, dict(inputs=x,protocol=PROTOCOL,history=hist, test=panel["sha256"]))
    d = read(p)
    require(d["inputs"] == x and digest(PROTOCOL) == digest(d["protocol"]), "input or protocol drift")
    panel = validate_panel(read(DIR/"panels/test_300.json"))
    require(panel["sha256"] == d["test"], "test drift")
    return panel


def library(arm, r):
    data = {}
    for k in range(5, r+1):
        d = read(dev_path(arm,k))
        require(d["model_sha256"] == sha(checkpoint(arm,k)), "dev weight")
        require(d["outcomes"] == [int(e["won"]) for e in d["episodes"]], "dev outcomes")
        assert_paired(data.get("v5",d), d)
        data[f"v{k}"] = d
    return data


def contract(r, route):
    history = {"v5":dict(domain="all",focused_workers=0)}
    if r == 7:
        history["v6"] = read(DIR/"calls/contract_r6/accepted.json")["answer"]
    card = old.build_capability_card(library("guided",r-1),route,history)
    prompt = (
        "As BiCoSkill's upper planner choose the next capability to improve for a team in SMACv2 Protoss 5v5. "
        "Maximize whole-team wins on new openings from the same distribution. The library starts from a generalist v5. "
        "Each round continues the latest model for 147456 PPO steps. Older versions are retained. After each round "
        "you can reassign one controller per opening group based on public initial observations. Routing estimates are "
        "noisy and can fail to transfer. Concentrated learning can reduce competence outside the target. "
        "Choose a domain and 4 or 8 of 16 workers for targeted practice. Other workers sample naturally. "
        "Choose all only if no targeted practice is justified. Weigh the number of recoverable losses, sample size, "
        "results of previous training, and the value of preserving general competence. State why and predict "
        "which team outcomes should change. balanced means 0-2 zealots, melee 3+, rare means colossus, spread means "
        "maximum ally distance > 5. Use only these paired development data. No tools or files. JSON only.\n"
        + json.dumps(dict(round=r,remaining_after=7-r,feedback=card),sort_keys=True))
    schema = old.contract_schema([f"v{r-1}"])
    schema["properties"]["focused_workers"]["enum"] = [4,8]
    return old.ask_llm(f"contract_r{r}",prompt,schema,run_dir=DIR)


def train(r, choice):
    parent, out = checkpoint("guided",r-1), checkpoint("guided",r).parent
    require(choice["init_from"] == f"v{r-1}" and choice["focused_workers"] in (4,8), "invalid contract")
    cfg = ROUNDS[r]
    if (out/"receipt.json").exists():
        rec = read(out/"receipt.json")
        require(rec["choice"] == choice and rec["init_sha"] == sha(parent)
                and rec["final"] == sha(out/"model_final.pt"), "training drift")
        require(rec["ledger"]["combat"] == sum(rec["ledger"].values()) == cfg["steps"], "step mismatch")
        return
    require(not out.exists() and torch.cuda.is_available(), "partial checkpoint or missing GPU")
    device = torch.device("cuda:0")
    print("Training",r,choice,flush=True)
    start = time.monotonic()
    # Reuse the original fixed-arm environment seed and identical PPO hyperparameters.
    vec = LedgerEnv(16, DIR/f"native_train_r{r}", 15320000+r*100)
    try:
        env = TreeGuidedCombatEnv(vec,read(old.INIT_D0_JSON)["contract"],device,choice)
        train_v41_ppo(
            env, out, f"mixed_r{r}", total_env_steps=cfg["steps"], regime="in_dist",
            seed=cfg["seed"], device=device, init_ckpt=parent, ref_ckpt=parent,
            override_logit_scale=1.0, kl_coef_start=0.015, kl_end_frac=0.25,
            entropy_coef_start=cfg["ent_start"], entropy_coef_end=cfg["ent_end"],
            actor_lr=cfg["actor_lr"], actor_lr_end=cfg["actor_lr_end"],
            critic_lr=cfg["critic_lr"], critic_lr_end=cfg["critic_lr_end"],
            clip_eps=cfg["clip_eps"], target_kl=cfg["target_kl"],
            rollout_len=128, chunk_len=16, ppo_epochs=5, num_mini_batch=2,
            warmup_critic_updates=3, log_interval_updates=12, contract_meta=choice)
        ledger = vec.counts()
        require(ledger["combat"] == sum(ledger.values()) == cfg["steps"], "native count")
        save_json(out/"receipt.json",dict(round=r,choice=choice,seed=cfg["seed"],ledger=ledger,
            init_sha=sha(parent),final=sha(out/"model_final.pt"),sampled_episodes=env.n_sampled,
            in_domain_episodes=env.n_in_domain,wall_clock_sec=round(time.monotonic()-start,1)))
    finally:
        vec.close()


def develop(workers):
    prepare()
    require(not (DIR/"test_lock.json").exists(), "already sealed")
    route = dict.fromkeys(CELLS,"v5")
    for r in (6,7):
        choice = contract(r,route)
        train(r,choice)
        dest = dev_path("guided",r)
        if not dest.exists():
            panel = read(old.DIR/"panels/dev_200.json")
            native = DIR/f"native_dev_r{r}"
            vec = LedgerEnv(workers,native,15430000+r*100)
            try:
                d = old.eval_single_controller_on_panel(vec,panel,checkpoint("guided",r))
                assert_paired(read(dev_path("fixed",5)), d)
                save_json(native/"steps.json",vec.counts())
                save_json(dest,d)
                print("Dev",r,d["wins"],d["n"],flush=True)
            finally:
                vec.close()
        route = old.llm_choose_route("guided",r,library("guided",r),DIR)["route"]
        print("Guided deployment",r,route,flush=True)
    old.llm_choose_route("fixed",7,library("fixed",7),DIR)
    print("Both deployments ready",flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("action",choices=("prepare","develop"))
    parser.add_argument("--workers",type=int,default=32)
    args = parser.parse_args()
    torch.set_num_threads(1)
    if args.action == "prepare":
        print(prepare()["sha256"])
    else:
        develop(args.workers)
