"""Repeat the frozen latest Protoss evaluator on H3 and cross the old comparator onto the latest panel."""
import os
import sys
import shutil
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
OLD = ROOT/"artifacts/races_20261121/protoss"
CURRENT = ROOT/"artifacts/dual_track_20261122/protoss"
BASE = "giant_cover_switch"
PRE = "four_unit"
sys.dont_write_bytecode = True
sys.path.insert(0,str(CURRENT))
import runner
from confirmation import reuse
runner.native.HERE = HERE
runner.HERE = HERE
os.environ["TMPDIR"] = str(HERE/"tmp")


def setup():
    for name in ("tmp","manifests","arms"):
        (HERE/name).mkdir(exist_ok=True)
    for file in (OLD/"manifests/H3.json", *[CURRENT/"manifests"/f"confirm{x}.json" for x in "ABC"],
                 CURRENT/"arms"/f"{BASE}.json", OLD/"arms"/f"{PRE}.json"):
        dest = HERE/file.parent.name/file.name
        if dest.exists():
            assert runner.native.sha(file)==runner.native.sha(dest)
        else:
            shutil.copyfile(file,dest)
    for arm in (BASE,PRE):
        runner.native.verify(runner.native.read(HERE/"arms"/(arm+".json"))["sources"])


def batch(jobs):
    with reuse():
        for job in jobs:
            runner.job(job)
    return len(jobs)


if __name__ == "__main__":
    from argparse import ArgumentParser
    cli=ArgumentParser()
    cli.add_argument("phase",choices=["smoke","full"])
    opt=cli.parse_args()
    setup()
    jobs = [("H3",BASE,i) for i in range(1,301)]
    jobs.extend((f"confirm{letter}",PRE,i) for i in range(1,101) for letter in "ABC")
    if opt.phase=="smoke":
        batch(jobs[:1])
    else:
        pending=[job for job in jobs if not (runner.native.home(*job)/"complete.json").exists()]
        with ProcessPoolExecutor(max_workers=10) as pool:
            for k,num in enumerate(pool.map(batch,[pending[i:i+6] for i in range(0,len(pending),6)])):
                if (k+1)%10==0:print("finished batches",k+1,flush=True)
