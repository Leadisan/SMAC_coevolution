"""Terran paired whole-game runner; training, validation and three sealed test manifests."""
import concurrent.futures as cf
import hashlib
import json
import os
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
PREVIOUS = ROOT / "artifacts/cycle_20261122/terran"
sys.path.append(str(PREVIOUS))
import run as native

native.HERE = HERE
os.environ["TMPDIR"] = str(HERE / "tmp")
for folder in ["tmp", "panels", "locks"]:
    (HERE/folder).mkdir(exist_ok=True)
SEEDS = {"Dev": (282190000, 24), **{f"Test{i+1}": (282200000+1000*i, 8) for i in range(3)}}

def write(path, record):
    path.write_text(json.dumps(record, ensure_ascii=False, indent=2))

def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()

def prepare():
    cfg = native.load_config(5, "terran")
    cfg["unit_balance"] = "native"
    for key,(seed,n) in SEEDS.items():
        path = HERE/"panels"/(key+".json")
        if not path.exists():
            manifest = native.generate_manifest(cfg,n,seed)
            native.validate_manifest(manifest)
            write(path,manifest)
    for name in ["join_line", "relay_open", "relay_guard", "target_tree", "both_tracks"]:
        path = HERE/"locks"/(name+".json")
        if path.exists():
            continue
        if name != "join_line" and not (HERE/(name+".py")).exists():
            continue
        files = dict(native.read(PREVIOUS/"locks/join_line.json"))
        if name in ("target_tree","both_tracks"):
            if not (HERE/"tree.json").exists():
                continue
            for ref in ["contest_heal", "volley_return"]:
                files.update(native.read(PREVIOUS/"locks"/(ref+".json")))
        own = ["experiment.py"]
        if name != "join_line":
            own += [name+".py", "features.py", "policies.py"]
        if name in ("target_tree", "both_tracks"):
            own += ["tree.json","fit.py"]
        for f in own:
            k=HERE/f;files[str(k.relative_to(ROOT))]=digest(k)
        write(path, files)

def run_job(job):
    split,arm,index=job
    lock=native.read(HERE/"locks"/(arm+".json"))
    if any(digest(ROOT/f)!=h for f,h in lock.items()):
        raise ValueError("frozen source changed for "+arm)
    native.retry(job)
    p = HERE/"games"/split/arm/f"{index:03}"/"result.json"
    r=native.read(p)
    return [split, arm, index, r["outcome"]]

if __name__=="__main__":
    prepare()
    if len(sys.argv)>1:
        stage,arms,workers=sys.argv[1:]
        jobs=[(k,arm,i) for k,(_,n) in SEEDS.items() if k.startswith(stage) for i in range(1,n+1) for arm in arms.split(",")]
        with cf.ProcessPoolExecutor(int(workers)) as ex:
            for row in ex.map(run_job,jobs):
                print(*row,flush=True)
