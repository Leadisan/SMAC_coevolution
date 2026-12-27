"""Matched continuation from V5.2 C1. No implicit resumption or test feedback."""
import argparse
import json
from pathlib import Path
import numpy as np
import torch
from jsonschema import Draft202012Validator
from paper_coev.coev_v5 import llm_driver
from paper_coev.coev_v5.ledger_env import LedgerEnv
from paper_coev.coev_v5.protocol_v5 import Exclusions, FROZEN, sha
from paper_coev.coev_v41.networks_v41 import train_v41_ppo
from paper_coev.coev_v52.run_v52_coev_main import V52AlignedCombatEnv
from paper_coev.protocol import digest, save_json, validate_panel
from .common import RUNS, V52, SHARED, fresh_panel, load, plan, read, require

DIR = RUNS / "v52r_paired_1520"
CONTROL = V52 / "branches/F10"
C1 = SHARED / "cb_v1/model_final.pt"
ROUNDS = {2:(137216,14003231), 3:(139264,14003331)}
MODEL = "gemini-4-neon-medium"
CELLS = ("compact_balanced", "compact_melee", "spread_balanced", "spread_melee")
DOMAINS = ("all","spread","compact","balanced","melee","with_rare","no_rare",*CELLS)
PRIMARY = [("guided_route","fixed_route"), ("guided_route","guided_latest")]
PROTOCOL = dict(
    population="fresh in-distribution Protoss 5v5, unconditional paired games",
    parent="V5.2 shared C1. Both arms preserve the original F10 option-off policy during combat training.",
    costs=dict(shared=122312, round2=137216, round3=139264, total=398792, shared_dev=13261),
    fixed="Reuse original F10 combat R2 and R3. The frozen D0 general curriculum and optimizer stay unchanged.",
    guided="LLM chooses a target domain and sampling fraction per round. Same native steps, RNG seeds, optimizer, starting weights at R2. Each R3 continues its own R2. No pre-option or regroup updates after C1.",
    proposals="After R2 select a public opening route and use its residual errors to propose D3. After R3 choose a final route. Both route arms have the same retained version choices.",
    controls="latest means always deploy the newest controller. The guided/latest arm replays the learned library, not an independently optimized downward-only process.",
    dev="100 new openings reused within development. Evaluate each of five retained controllers once. Cache identical weights.",
    blind="300 fresh openings. All plans frozen before any test. Evaluate one deterministic full trajectory per distinct plan and case. Reuse identical plans.",
    primary=PRIMARY, family="two-sided exact paired McNemar with Holm at .05 for two primary tests",
    secondary="interaction (guided_route-guided_latest)-(fixed_route-fixed_latest), and all other contrasts exploratory",
    scope="one matched continuation. No inference across training seeds. This is a follow-up, not a rerun of the V5.2 regroup factorial.",
    cells=CELLS, domains=DOMAINS, model=MODEL, rounds=ROUNDS,
)


def controller(kind,r):
    if r == 1:
        return C1
    return (CONTROL if kind=="fixed" else DIR/"guided") / f"combat_r{r}/model_final.pt"


def cell(layout, melee):
    return layout+("_melee" if melee>=3 else "_balanced")


def matches(sp, target):
    xy = np.asarray(sp["ally_start_positions"], dtype=float)
    layout = "spread" if np.max(np.linalg.norm(xy[:,None]-xy[None,:],axis=-1))>5 else "compact"
    team = sp["ally_team"]
    m = sum(x=="zealot" for x in team)
    return target in ("all",layout,cell(layout,m),"melee" if m>=3 else "balanced",
                      "with_rare" if "colossus" in team else "no_rare")


class GuidedCombat(V52AlignedCombatEnv):
    """Only the sampling distribution differs from the reference F10 PPO."""
    def __init__(self,vec,contract,device,choice):
        super().__init__(vec,plan("none"),contract,None,device)
        self.choice = choice
        self.n = self.hit = 0

    def _next_spec(self,i):
        target = self.choice["domain"]
        focused = i < self.choice["focused_workers"] and target != "all"
        for _ in range(512):
            sp = self.factories[i].next_spec()
            hit = matches(sp,target)
            if not focused or hit:
                self.n += 1
                self.hit += int(hit)
                return sp
        raise RuntimeError("unsatisfied curriculum, no silent fallback")


def obj(fields):
    return dict(type="object",properties=fields,required=list(fields),additionalProperties=False)


def decision_schema():
    return obj(dict(need=dict(type="string",minLength=5),domain=dict(type="string",enum=list(DOMAINS)),
                    focused_workers=dict(type="integer",enum=[4,8,12]),
                    expected_team_change=dict(type="string",minLength=5)))


def ask(name, prompt, schema):
    # Keep failed attempts. No synthetic fallback and no retry of a valid decision.
    folder = DIR/"calls"/name
    if (folder/"accepted.json").exists():
        rec = read(folder/"accepted.json")
        require(rec["input"] == digest([prompt,schema,MODEL]), "changed prompt on resume")
        Draft202012Validator(schema).validate(rec["answer"])
        return rec["answer"]
    folder.mkdir(parents=True,exist_ok=True)
    out = folder/f"attempt_{len(list(folder.glob('attempt_*'))):02d}"
    answer = llm_driver.request(prompt,schema,out,provider="agy",model=MODEL,timeout=360)
    Draft202012Validator(schema).validate(answer)
    save_json(folder/"accepted.json",dict(input=digest([prompt,schema,MODEL]),answer=answer,attempt=out.name))
    return answer


def choose(r,card):
    prompt = (
        "You direct a cooperative team in the SMACv2 simulator. Maximize full-episode wins on the original "
        "distribution. Decide what the team needs to learn next, using only the supplied development feedback. "
        "The existing skill controllers remain usable. PPO continues from the most recent controller and produces "
        "one new controller. Later you can assign one retained controller per opening group. No extra training "
        "budget, no regroup step. All updates are whole-game training. Choose the fraction of 16 workers "
        "focused on one target, the rest sample the original distribution. 'all' means all workers are general. "
        "Balanced here includes 0-2 zealots, melee means 3-5. With_rare means at least one colossus. "
        "Spread means max pairwise initial ally distance above 5. Guard against sparse groups and regression. "
        "Explain the missing capability and predict how to test its team value. Output JSON only. "
        "No commands, files, history, tools or web.\n"+
        json.dumps(dict(round=r,steps=ROUNDS[r][0],feedback=card),sort_keys=True))
    return ask(f"d{r}",prompt,decision_schema())


def inputs():
    for f,h in FROZEN.items():
        require(sha(f)==h,str(f))
    paths = [C1, SHARED/"card_C1.json", V52/"init_P0_D0.json",
             Path(__file__), Path(__file__).with_name("common.py"), Path(__file__).with_name("stats.py")]
    for sub in ["coev_v52/run_v52_coev_main.py","coev_v41/networks_v41.py","coev_v5/ledger_env.py",
                "coev_v5/llm_driver.py","protocol.py"]:
        paths.append(RUNS.parent/sub)
    summary = read(V52/"v52_summary.json")
    require(summary["branch_train_steps"]["F10"]==398792,"reference budget")
    for r,(steps,seed) in ROUNDS.items():
        ctrl = controller("fixed",r)
        log = ctrl.parent/"train_log.json"
        meta = read(log)["meta"]
        require(meta["env_steps_trained"]==steps and meta["seed"]==seed and
                Path(meta["init_ckpt"])==controller("fixed",r-1), "control lineage")
        pd = read(CONTROL/f"round{r}_P_D.json")
        require(pd["P"]["regroup_version"]=="none" and pd["D"]==read(V52/"init_P0_D0.json")["contract"],
                "control recipe")
        paths += [ctrl, log, CONTROL/f"round{r}_P_D.json"]
    return {str(p):sha(p) for p in paths}


def prepare(execute):
    require(not DIR.exists(),"refuse to replace study")
    ex = Exclusions.historical()
    panels = {k:fresh_panel(ex,"v52r_"+k,s,n) for k,s,n in
              [("measure",15200000,100),("test",15250000,300)]}
    frozen = dict(protocol=PROTOCOL,history=ex.files,inputs=inputs(),
                  panels={k:p["sha256"] for k,p in panels.items()})
    for kind,r in [("fixed",1),("fixed",2),("fixed",3)]:
        load(controller(kind,r))
    print("matched preflight",frozen["panels"],flush=True)
    if execute:
        DIR.mkdir(exist_ok=False)
        save_json(DIR/"protocol.json",frozen)
        for k,p in panels.items():
            save_json(DIR/f"panels/{k}.json",p)


def verify():
    rec = read(DIR/"protocol.json")
    require(rec["inputs"]==inputs() and digest(rec["protocol"])==digest(PROTOCOL),"input drift")
    for k,h in rec["panels"].items():
        require(validate_panel(read(DIR/f"panels/{k}.json"))["sha256"]==h,"panel changed")


def train(r,choice,device):
    verify()
    steps, seed = ROUNDS[r]
    parent = controller("guided",r-1)
    require(parent.exists(), "missing parent")
    out = controller("guided",r).parent
    require(not out.exists() and not (DIR/"test_lock.json").exists(),"training after freeze or existing output")
    print("training",r,steps,choice,flush=True)
    d = read(V52/"init_P0_D0.json")["contract"]
    vec = LedgerEnv(16,DIR/f"native_train_r{r}",14000007)
    try:
        env = GuidedCombat(vec,d,device,choice)
        train_v41_ppo(env,out,f"guided_r{r}",total_env_steps=steps,regime="in_dist",seed=seed,device=device,
                      init_ckpt=parent,ref_ckpt=parent,override_logit_scale=1.,
                      kl_coef_start=.015,kl_end_frac=.25,entropy_coef_start=d["combat_entropy_coef"],
                      entropy_coef_end=.0005,actor_lr=d["combat_actor_lr"],actor_lr_end=2e-5,
                      critic_lr=6e-4,critic_lr_end=6e-5,clip_eps=.15,target_kl=.025,rollout_len=128,
                      chunk_len=16,ppo_epochs=5,num_mini_batch=2,warmup_critic_updates=3,
                      log_interval_updates=8,contract_meta=choice)
        ledger = vec.counts()
        require(ledger["combat"]==steps==sum(ledger.values()),"step mismatch")
        save_json(out/"receipt.json",dict(ledger=ledger,seed=seed,init=sha(parent),final=sha(out/"model_final.pt"),
                                         requested=env.n,in_domain=env.hit,choice=choice))
    finally:
        vec.close()


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--prepare",action="store_true")
    ap.add_argument("--train-r2",action="store_true")
    ap.add_argument("--device",default="cuda")
    args = ap.parse_args()
    torch.set_num_threads(1)
    if args.prepare or not args.train_r2:
        prepare(args.prepare)
    if args.train_r2:
        verify()
        choice = choose(2,read(SHARED/"card_C1.json"))
        train(2,choice,torch.device(args.device))


if __name__=="__main__":
    main()
