"""Resume-safe V15-G scheduler. No score-based restarts, no blind results in planning."""
from __future__ import annotations
from collections import Counter
from pathlib import Path
import datetime
import fcntl
import os
import shutil
import subprocess
import time
import traceback

from .run_v15 import (
    BLIND_PANELS, STUDY_ROOT as OUT, ORIGINAL, ROOT, MODEL, read, save_json, sha,
    seed_dir, load_panel_v15, require, assert_paired, seal_seed_v15,
)
from paper_coev.coev_v5.ledger_env import read_journal
from paper_coev.coev_v5.protocol_v5 import FROZEN

BASE = Path(__file__).resolve().parent
SEEDS = [8100, 8200, 8300]
ARMS = ["arm_bicoskill","arm_decoupled","arm_myopic","arm_planonly","arm_explonly","arm_geneq"]
PREFIX = dict(arm_bicoskill="bico", arm_decoupled="dec", arm_myopic="myo", arm_explonly="expl")
LOG = OUT / "logs"
GiB = 1024**3


def now():
    return datetime.datetime.now().astimezone().isoformat(timespec="seconds")


def log(*a):
    print(now(), *a, flush=True)


def counts(directory):
    paths = sorted(directory.glob("worker_*.steps"))
    require(len(paths)==10, f"expected 10 workers {directory}")
    c = Counter()
    for p in paths:
        c.update(read_journal(p))
    return +c


def inputs():
    proto = read(OUT/"protocol.json")
    require(proto["model"]==MODEL and proto["effort"]=="high" and proto["seeds"]==SEEDS, "protocol")
    require(sha(ORIGINAL/"protocol.json")==proto["source_protocol_sha"],"source changed")
    for f,h in FROZEN.items():
        require(sha(f)==h, f"frozen code drift {f}")
    require(len(proto["panels"])==7, "missing panel")
    seen = set()
    for k in proto["panels"]:
        panel=load_panel_v15(k)
        cases={x["case_id"] for x in panel["cases"]}
        require(len(cases)==panel["n_episodes"] and not (seen & cases), f"overlap {k}")
        seen.update(cases)
    files = [*BASE.parent.joinpath("coev_v15").glob("*.py"),
             BASE/"run_v15.py", BASE/"upper.py", BASE/"job.sh", BASE/"batches.py",
             BASE.parent/"coev_v9/paired.py", BASE/"report.py", BASE/"diagnostic.py",
             BASE.parent/"coev_v9/upper.py", BASE.parent/"coev_v14/upper.py",
             BASE.parent/"coev_v5/llm_driver.py", OUT/"protocol.json"]
    hashes={str(f.relative_to(ROOT)):sha(f) for f in files}
    p=OUT/"design.json"
    if p.exists():
        require(read(p)["hashes"]==hashes,"design changed, review before resuming")
    else:
        save_json(p, dict(created=now(), hashes=hashes, first_task="shared full/decoupled, then branch",
                          diagnostics="Dev: R1 parent vs trained under the exact same practice rules. Never given to planner or used for selection."))


def validate_k0(s):
    orig=seed_dir(s, ORIGINAL)
    k=seed_dir(s)/"k0"
    if not (k/"state.json").exists() or not (LOG/f"build_k0_s{s}.exit").exists() or (LOG/f"build_k0_s{s}.exit").read_text().strip()!="0":
        return False
    st=read(k/"state.json")
    man=read(k/"k0_manifest.json")
    require(st["seed"]==s and st["k0_steps"]==man["total_k0_steps"]==180000, "K0 steps")
    for key in ("gen_bc","k0"):
        require(sha(Path(st[key+"_ckpt"]))==st[key+"_sha"]==man[key+"_sha"],key+" hash")
    require(counts(orig/"ledgers/build_k0")==Counter(demo=20000,skill_train=160000), "K0 journal")
    total=0
    for key,panel in (("exp","dev_explore_120"),("conf","dev_confirm_120")):
        d=read(Path(st[f"k0_{key}_path"]))
        assert_paired(d,d)
        require(d["n"]==len(d["episodes"])==120 and d["panel_sha256"]==load_panel_v15(panel)["sha256"],"K0 dev cases")
        require(sum(int(e["won"]) for e in d["episodes"])==d["wins"]==st[f"k0_{key}_wins"], "K0 wins")
        total+=sum(e["ep_len"] for e in d["episodes"])
    require(counts(seed_dir(s)/"ledgers/eval_k0")==Counter(dev_eval=total),"K0 evaluation ledger")
    new=seed_dir(s)/"k0/state.json"
    if not (k/"reviewed.json").exists():
        save_json(k/"reviewed.json",dict(state_sha=sha(new),at=now()))
        log("verified K0",s,"explore",st["k0_exp_wins"],"confirm",st["k0_conf_wins"])
    require(read(k/"reviewed.json")["state_sha"]==sha(new),"K0 drift")
    return True


def check_seed(s):
    d=seed_dir(s)
    require(validate_k0(s),"missing K0")
    for arm in ARMS:
        a=read(d/arm/"state.json")
        require(a["seed"]==s and a["total_rl_steps"]==(180000 if arm=="arm_planonly" else 600000),arm+" budget")
        require(sha(Path(a["final_ckpt"]))==a["final_sha"],arm+" weights")
        if arm in PREFIX:
            for r in [1,2,3]:
                (p,) = (d/arm).glob(f"r{r}_*/dual_phase_receipt.json")
                rec=read(p)
                c=counts(d/"ledgers"/f"{PREFIX[arm]}_r{r}")
                require(c==Counter(skill_train=140000)==+Counter(rec["ledger"]), "training receipt mismatch")
                for phase,budget in [("phase_a",56000),("phase_b",84000)]:
                    x=rec[phase]
                    require(x["native_env_steps"]==budget and sha(Path(x["final_ckpt"]))==x["final_sha"],"phase mismatch")
                    require(x["max_frozen_drift"]==0,"frozen drift")
        if arm=="arm_geneq":
            require(counts(d/"ledgers/geneq_580k")==Counter(combat=580000),"GEN journal")
    for p in sorted((d/"calls").glob("*/accepted.json")):
        item=read(p)
        require(item["model_requested"]==MODEL and item["effort"]=="high" and item["model_reported"] in [None,MODEL],"planner drift")
    b=read(d/"arm_bicoskill/state.json")
    for m in b["milestones"].values():
        require(sha(Path(m["ckpt"]))==m["sha"], "milestone drift")


def seal():
    inputs()
    for s in SEEDS:
        check_seed(s)
    plans={s:seal_seed_v15(s) for s in SEEDS}
    w={a["policy_ckpt"] for p in plans.values() for a in p["plans"].values() if a["policy_ckpt"]}
    rec=dict(lock_sha={str(s):sha(seed_dir(s)/"test_lock.json") for s in SEEDS},
             protocol_sha=sha(OUT/"protocol.json"),weights={f:sha(Path(f)) for f in sorted(w)},
             design_sha=sha(OUT/"design.json"))
    p=OUT/"sealed.json"
    if p.exists():
        require(rec==read(p),"seal mismatch")
    else:
        save_json(p,rec)
        log("all seeds sealed",rec["lock_sha"])


def status(j):
    name,s,gpu,port,*p=j
    tag=f"{name}_s{s}"+("_"+p[0] if p else "")
    path=LOG/(tag+".exit")
    if not path.exists():
        return "waiting"
    x=path.read_text().strip()
    if x.startswith("running ") and Path("/proc",x.split()[1]).exists():
        return "running"
    if x=="0" and (name=="eval_panel" or (seed_dir(s)/name/"state.json").exists()):
        return "complete"
    return "failed"


def launch(j):
    name,s,gpu,port,*p=j
    log("starting",j)
    return subprocess.Popen(["bash",str(BASE/"job.sh"),*map(str,j)],cwd=ROOT)


def free_gib():
    return int(next(l for l in Path("/proc/meminfo").read_text().splitlines() if l.startswith("MemAvailable:")).split()[1])/1024**2


def jobs(blind):
    if blind:
        return [("eval_panel",s,(i+3*k)%4,10*(3*k+i),panel) for k,panel in enumerate(BLIND_PANELS) for i,s in enumerate(SEEDS)]
    slots={"arm_bicoskill":[5,6,7],"arm_decoupled":[3,4,8],"arm_myopic":[0,1,2],
           "arm_planonly":[12,13,14],"arm_explonly":[12,13,14],"arm_geneq":[9,10,11]}
    devices={"arm_bicoskill":[0,1,2],"arm_decoupled":[1,2,3],"arm_myopic":[2,3,0],
             "arm_planonly":[0,2,3],"arm_explonly":[0,2,3],"arm_geneq":[3,0,1]}
    return [(a,s,devices[a][i],10*slots[a][i]) for a in ARMS for i,s in enumerate(SEEDS)]


def run(blind):
    work=jobs(blind)
    running={}
    imported=set()
    last=None
    last_log=0
    while True:
        for j,proc in list(running.items()):
            if proc.poll() is not None:
                log("exit",j,proc.returncode)
                del running[j]
        if not blind:
            for s in SEEDS:
                if s not in imported and validate_k0(s):
                    imported.add(s)
        states={j:status(j) for j in work}
        info={f"{j[0]}_{j[1]}"+(f"_{j[4]}" if len(j)>4 else ""):v for j,v in states.items()}
        mem=free_gib()
        save_json(OUT/"heartbeat.json",dict(at=now(),phase="blind" if blind else "training",available_GiB=round(mem,1),k0=sorted(imported),jobs=info))
        if last!=info or time.time()-last_log>300:
            log("jobs",dict(Counter(states.values())),"failed",[j for j,v in states.items() if v=="failed"],"available GiB",round(mem,1))
            last,last_log=info,time.time()
        if all(v=="complete" for v in states.values()):
            return
        if mem>32 and shutil.disk_usage(OUT).free>20*GiB:
            for j in work:
                if states[j]!="waiting" or j in running:
                    continue
                a,s,device,port,*_=j
                if not blind:
                    if s not in imported:
                        continue
                    if a not in ("arm_bicoskill","arm_geneq") and len(imported)<3:
                        continue
                    if a=="arm_decoupled" and not (seed_dir(s)/f"decisions/demand_s{s}_shared_first.json").exists():
                        continue
                    if a=="arm_explonly" and not (seed_dir(s)/"arm_planonly/state.json").exists():
                        continue
                if any(x[3]==port and v=="running" for x,v in states.items()):
                    continue
                # Count GPU and native worker memory even during LLM pauses.
                n=sum(v=="running" for v in states.values())+(3-len(imported) if not blind else 0)
                if n>=14:
                    break
                running[j]=launch(j)
                break
        time.sleep(8)


def main():
    with open(LOG/"supervisor.lock","w") as f:
        fcntl.flock(f,fcntl.LOCK_EX|fcntl.LOCK_NB)
        log("supervisor",os.getpid())
        inputs()
        run(False)
        seal()
        run(True)
        log("evaluation exited cleanly")
        subprocess.run([os.sys.executable,"-Bu","-m","paper_coev.coev_v15_gpt.report"],cwd=ROOT,check=True)
        log("complete")

if __name__=="__main__":
    main()
