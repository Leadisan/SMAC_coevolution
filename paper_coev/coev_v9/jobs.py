"""Shared paired development queue. Atomic jobs can also run on released GPUs."""
import fcntl
import time
from pathlib import Path
from .stage1 import (DIR, DisjointPortLedgerEnv, _next_ledger_dir, read, validate_panel, save_json,
                     sha, digest, require)
from .feedback import evaluate

Q=DIR/"dev_jobs"
DEV=("dev_explore_150","dev_confirm_150")

def enqueue(label,proposals,slots,ckpt):
    # Cache identical evals by content even if multiple tracks ask for them.
    policy_hash=sha(ckpt)
    Q.mkdir(exist_ok=True,parents=True)
    paths={}
    for key,(panel,program) in proposals.items():
        require(panel in DEV,"forbidden feedback panel")
        job=dict(panel=panel,program=program,slots=slots,ckpt=str(ckpt),policy_sha=policy_hash)
        j=digest(job)
        path=Q/(j+".json")
        if not path.exists():
            save_json(path,job)
        paths[key]=path
    save_json(DIR/"development"/(label+".json"),{k:p.name for k,p in paths.items()})
    return paths

def output(path):
    return DIR/"development/cache"/path.name

def run_one(path,device,workers,offset):
    with path.with_suffix(".lock").open("a") as lock:
        try:
            fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        except BlockingIOError:
            return False
        if output(path).exists():
            return False
        job=read(path)
        require(digest(job)==path.stem and job["panel"] in DEV,"job signature")
        ckpt=Path(job["ckpt"])
        require(sha(ckpt)==job["policy_sha"],"checkpoint drift")
        h=read(DIR/"protocol.json")["panels"]
        panel=validate_panel(read(DIR/"panels"/(job["panel"]+".json")))
        require(h[job["panel"]]==panel["sha256"],"panel drift")
        vec=DisjointPortLedgerEnv(workers,_next_ledger_dir(DIR,"dev_"+path.stem[:18]),21800000,port_slot_offset=offset)
        try:
            vec.dev_hashes={h[k] for k in DEV}
            evaluate(vec,panel,job["program"],job["slots"],ckpt,device,output(path))
        finally:
            vec.close()
    return True

def batch(label,proposals,slots,ckpt,device,workers,offset):
    paths=enqueue(label,proposals,slots,ckpt)
    while True:
        missing=[p for p in paths.values() if not output(p).exists()]
        if not missing:
            return {k:read(output(p)) for k,p in paths.items()}
        if not any(run_one(p,device,workers,offset) for p in missing):
            time.sleep(3)

def assist(device,workers,offset):
    for p in sorted(Q.glob("*.json"),key=lambda p:p.stat().st_mtime):
        if not output(p).exists() and run_one(p,device,workers,offset):
            return True
    return False
