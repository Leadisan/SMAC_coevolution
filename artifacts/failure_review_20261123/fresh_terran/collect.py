"""Run two previously frozen Terran controllers on new naturally drawn mirror openings."""
from concurrent.futures import ProcessPoolExecutor, as_completed
from contextlib import contextmanager, redirect_stderr, redirect_stdout
from pathlib import Path
import gzip
import json
import os
import sys

sys.dont_write_bytecode = True
HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
OLD = ROOT/"artifacts/dual_track_20261122/terran"
CYCLE = ROOT/"artifacts/cycle_20261122/terran"
sys.path[:0] = [str(OLD),str(CYCLE)]
import run as native
from pysc2.run_configs.platforms import Linux

native.HERE = HERE
os.environ["TMPDIR"] = str(HERE/"tmp")
STAGES = {"S1":285200000,"S2":285201000,"S3":285202000}
ARMS = ("join_line","both_tracks")


def prepare():
    for dirname in ("panels","locks","tmp"):
        (HERE/dirname).mkdir(exist_ok=True)
    for arm in ARMS:
        old_lock=OLD/"locks"/(arm+".json")
        lock=native.read(old_lock)
        for name,digest in lock.items():
            assert native.sha(ROOT/name)==digest, name
        (HERE/"locks"/old_lock.name).write_bytes(old_lock.read_bytes())
    cfg = native.load_config(5,"terran")
    cfg["unit_balance"]="native"
    for stage,start in STAGES.items():
        dest=HERE/"panels"/(stage+".json")
        if not dest.exists():
            manifest=native.generate_manifest(cfg,200,start)
            native.validate_manifest(manifest)
            native.write(dest,manifest)
    (HERE/"panels"/"parity.json").write_bytes((OLD/"panels"/"Confirm1.json").read_bytes())
    def layouts(manifest):
        for ep in manifest["episodes"]:
            e=ep["episode_config"]
            yield ep["sc2_seed"],native.digest([e["team_gen"]["ally_team"],e["team_gen"]["enemy_team"],e["ally_start_positions"]["item"],e["enemy_start_positions"]["item"]])
    past_s,past_l=set(),set()
    for base in [OLD/"panels",OLD/"second/panels",CYCLE/"panels",ROOT/"artifacts/races_20261121/terran/panels"]:
        for p in base.glob("*.json"):
            for s,l in layouts(native.read(p)):
                past_s.add(s);past_l.add(l)
    new = [x for stage in STAGES for x in layouts(native.read(HERE/"panels"/(stage+".json")))]
    assert len(new)==len({s for s,l in new})==len({l for s,l in new})==600
    assert not ({s for s,l in new}&past_s or {l for s,l in new}&past_l)
    out = dict(starts=STAGES,independent_per_block=200,arms=ARMS,previous_seeds=len(past_s),
               common_prior_seeds=0,common_prior_exact_layouts=0,
               scope="Natural-case research bank. No training or outcome-based enrollment. Frozen policies receive public states only. Record in-game ground truth separately following each action, including at terminal.")
    native.write(HERE/"protocol.json",out)


@contextmanager
def reuse():
    start,close=Linux.start,native.ReplayableEnv.close
    proc=None
    def launch(self,*args,**kwargs):
        nonlocal proc
        if proc is None:
            proc=start(self,*args,**kwargs)
        return proc
    def detach(env):
        env.env._sc2_proc=None
    Linux.start,native.ReplayableEnv.close=launch,detach
    try:
        yield
    finally:
        Linux.start,native.ReplayableEnv.close=start,close
        if proc is not None:
            proc.close()


def audit_units(env):
    def pack(units):
        return {str(i):[u.unit_type,round(u.health,3),round(u.pos.x,3),round(u.pos.y,3)]
                for i,u in units.items()}
    return [env._obs.observation.game_loop,pack(env.agents),pack(env.enemies)]


def run_one(task):
    stage,arm,i=task
    d=HERE/"games"/stage/arm/f"{i:03}"
    truth=d/"observed_after.json.gz"
    if (d/"result.json").exists():
        if truth.exists():return
        raise RuntimeError(f"Incomplete trajectory in {d}")
    records=[]
    original_initial,original_after=native.initial_state_digest,native.action_feedback
    def initial(env):
        records.append(audit_units(env))
        return original_initial(env)
    def after(env,last_loop):
        result=original_after(env,last_loop)
        records.append(audit_units(env))
        return result
    native.initial_state_digest,native.action_feedback=initial,after
    try:
        native.run(task)
    finally:
        native.initial_state_digest,native.action_feedback=original_initial,original_after
    result=native.read(d/"result.json")
    assert len(records)==result["steps"]+1 and result["errors"]==0
    with gzip.open(truth,"wt") as f:
        json.dump(records,f,separators=(",",":"))


def batch(jobs):
    with open(os.devnull,"w") as quiet, redirect_stdout(quiet),redirect_stderr(quiet),reuse():
        for task in jobs:
            run_one(task)
    return len(jobs)


def parity():
    jobs=[("parity",arm,i) for i in (1,4,7) for arm in ARMS]
    batch(jobs)
    tests=[]
    for stage,a,i in jobs:
        p=HERE/"games"/stage/a/f"{i:03}"
        q=OLD/"games"/"Confirm1"/a/f"{i:03}"
        with gzip.open(p/"trace.json.gz") as x,gzip.open(q/"trace.json.gz") as y:
            assert json.load(x)==json.load(y)
        n,o=(native.read(d/"result.json") for d in [p,q])
        assert all(n[k]==o[k] for k in ["seed","initial","scenario","outcome","steps","info","version","errors"])
        tests.append(dict(seed=n["seed"],arm=a,steps=n["steps"]))
    native.write(HERE/"parity.json",tests)


def main():
    prepare()
    if sys.argv[1]=="init":return
    if not (HERE/"parity.json").exists():parity()
    tasks=[(s,a,i) for i in range(1,201) for s in STAGES for a in ARMS
           if not (HERE/"games"/s/a/f"{i:03}"/"observed_after.json.gz").exists()]
    batches=[tasks[i:i+8] for i in range(0,len(tasks),8)]
    with ProcessPoolExecutor(10) as pool:
        futures=[pool.submit(batch,jobs) for jobs in batches]
        completed=0
        for future in as_completed(futures):
            completed+=future.result()
            if completed%80==0 or completed==len(tasks):print(completed,"/",len(tasks),flush=True)

if __name__=="__main__":
    main()
