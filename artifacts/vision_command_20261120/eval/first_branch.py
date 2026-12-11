"""Descriptive terminal outcomes grouped by the first genuine command change."""
from collections import Counter, defaultdict
import sys

from experiment import BASE, HERE, manifest, read, write
from results import checked


def review(arm, splits):
    groups = defaultdict(Counter)
    cases = []
    root = HERE/"reports"/arm
    for split in splits:
        assert split in ("D1","D2","R")
        pairs = read(root/f"{split}_pairs.json")
        for pair,scene in zip(pairs,read(manifest(split))["episodes"],strict=True):
            step = pair["actual_first_divergence"]
            if step is None:
                groups["no_difference"]["n"] += 1
                continue
            index = pair["scene"]
            _,original = checked(split,BASE,index,scene)
            _,candidate = checked(split,arm,index,scene)
            old,new = original[step-1],candidate[step-1]
            phase,why = new["tactic"]["phase"],new["tactic"]["trigger"]
            delta = (pair["candidate"]=="win")-(pair["baseline"]=="win")
            assert old["before"]==new["before"] and old["actions"]!=new["actions"]
            group = groups[f"{phase}/{why}"]
            group["n"] += 1
            group["gained"] += delta>0
            group["lost"] += delta<0
            cases.append(dict(seed=pair["seed"],step=step,phase=phase,reason=why,baseline=pair["baseline"],
                              candidate=pair["candidate"],original_orders=old["actions"],new_orders=new["actions"]))
    write(root/("first_branch_"+"_".join(splits)+".json"),dict(
        interpretation="Groups defined at the first divergence. Terminal changes include all subsequent controller decisions.",
        cohorts=groups,cases=cases))


if __name__=="__main__":
    review(sys.argv[1],sys.argv[2:])
