"""P9 Craftax-Coop round-two T/D exchange. Never write into the P9 tree."""
import argparse
from contextlib import contextmanager
import fcntl
from functools import lru_cache
import json
import os
from pathlib import Path

import numpy as np
import contract as ct
from common4 import B, T, W as P9, SEEDS, digest, array, layouts, load, sha
from train import batch, preflight, restore, resize, dim, jax, template
from checks import check_record

HERE = Path(__file__).resolve().parent
PAPER = HERE.parents[1]
OUT = PAPER / "runs/p9_exchange/craft"
MANIFEST = PAPER / "reviews/20261227_bicoskill/exchange_plans.jsonl"
MANIFEST_SHA = "644c5e9091baeee635482e6afe842d3ab4bc5df5b734102a4469de8f880cf3d6"
P9_SEAL_SHA = "edbd6f54b8b1294313dd5f76966db2992a834e56995fd1e27976b859cc290ebc"
P8_IDS = PAPER / "runs/craft_coop_p8/train_ids.npy"
ARMS = {"FF":"112", "FO":"FO", "OF":"OF", "OO":"open2"}
NEW = ("FO", "OF")
ID_SEED, LAYOUT_KEY = 2911222701, 2911222702
WORLD_KEYS = [721000, 721100]
assert P9 == PAPER / "runs/bicoskill_p9/craft"
assert sha(P9/"sealed.json") == P9_SEAL_SHA and sha(MANIFEST) == MANIFEST_SHA
SEAL = load(P9/"sealed.json")
PLANS = {(r["seed"],r["arm"]): r for r in map(json.loads,MANIFEST.read_text().splitlines())
         if r["domain"] == "craft"}
assert len(PLANS) == 48 and B == 1024 and T == 18
BUILD = digest([sha(Path(__file__)), sha(HERE/"run.sh"), MANIFEST_SHA, P9_SEAL_SHA])


def check_original():
    # Verify the P9 dependencies used by this phase. SMAC artifacts are independent.
    for group in ["base", "planner", "craft"]:
        filename = P9.parent / (group + ".sha256")
        assert sha(filename) == SEAL["manifest"][group]
        for line in filename.read_text().splitlines():
            checksum, name = line.split(maxsplit=1)
            if name.startswith(("paper_coev/p9/craft/", "paper_coev/craft_coop/",
                                "paper_coev/craft_p2/", "paper_coev/runs/bicoskill_p9/craft/")) or name in (
                                    "paper_coev/protocol.py", "paper_coev/p9/contract.py",
                                    "paper_coev/p9/env.sh"):
                assert sha(PAPER.parent/name) == checksum, name
    assert sha(P8_IDS) == "0f8cf91dea2eee628dcef715670a913335bded99acc354b4be03fe26df440549"


def panel():
    ids, ids8 = np.load(P9/"train_ids.npy"), np.load(P8_IDS)
    # P8's second miner condition reuses the same draws as the original condition.
    consumed = np.unique(np.concatenate([
        np.random.default_rng(offset + 100*s+t).choice(pool,B,replace=False)
        for offset,pool,seeds in [(135000000,ids,SEEDS), (95000000,ids8,[30201,30202])]
        for s in seeds for t in range(41)]))
    eligible = np.setdiff1d(ids, consumed)
    assert len(eligible) == 25936
    fresh = np.random.default_rng(ID_SEED).choice(eligible,2*B,replace=False)
    assert not np.intersect1d(fresh,np.load(P9/"eval_ids.npy")).size
    assert not np.intersect1d(fresh,consumed).size
    assert len(np.unique(fresh)) == 2048
    return fresh, layouts(fresh,LAYOUT_KEY)


@contextmanager
def locked(path):
    path.parent.mkdir(parents=True,exist_ok=True)
    with path.open("a") as fp:
        fcntl.flock(fp, fcntl.LOCK_EX)
        yield


def atomic_array(path, write):
    tmp = path.with_suffix(f".{os.getpid()}.part")
    with tmp.open("wb") as fp:
        write(fp)
    tmp.replace(path)


@lru_cache(None)
def original(s, node):
    d = P9/str(s)
    filename = d/(node+".json")
    assert sha(filename) == SEAL["stages"][f"{s}/{node}"]
    record = load(filename)
    assert sha(filename.with_suffix(".npz")) == record["model"]
    if node == "base":
        assert sha(d/"base_dev.npz") == record["devsha"]
    return record


def validate_stage(s, arm, record):
    p = PLANS[s,arm]
    assert record["parent"] == "init1" and record["origin"] == p["parent_sha"]
    assert record["bank"] == p["bank"] and record["tactics"] == p["tactics"]
    assert [dict(batch=x["batch"], rng=x["rng"], panel=x["panel"])
            for x in record["ledger"]] == p["schedule"]
    assert [x["steps"] for x in record["ledger"]] == [B*T]*3
    if arm in NEW:
        assert record["seed"] == s and record["name"] == arm and record["build"] == BUILD
        assert record["manifest"] == MANIFEST_SHA
        assert sha(OUT/str(s)/(arm+".npz")) == record["model"]


def validate_inputs(s):
    d = P9/str(s)
    original(s,"base")
    parent = original(s,"init1")
    plans = {key:d/"plans"/name for key,name in [("F","joint2.json"),("O","open2.json")]}
    for arm in ARMS:
        p = PLANS[s,arm]
        assert p["parent"] == "init1" and p["parent_sha"] == parent["model"]
        assert p["joint_steps"] == B*T*3 == 55296
        assert p["T_plan_sha"] == sha(plans[arm[0]]) and p["D_plan_sha"] == sha(plans[arm[1]])
        tac, demand = load(plans[arm[0]]), load(plans[arm[1]])
        assert p["tactics"] == {field:tac[field] for field in ct.blank()}
        assert p["bank"] == parent["bank"] + demand["invent"]
        assert p["schedule"] == PLANS[s,"FF"]["schedule"]
        if arm in NEW:
            assert p["existing_node"] is None
        else:
            assert p["existing_node"] == ARMS[arm]
            validate_stage(s,arm,original(s,ARMS[arm]))


def inputs(s):
    for t in [35,36,37]:
        x = array(s,t)
        sched = dict(batch=t,rng=s*1000+t*20,panel=digest(x.tolist()))
        assert sched == PLANS[s,"FF"]["schedule"][t-35]
        yield x,sched


def check(seeds):
    # No simulator initialization, model updates, data generation on disk or evaluation.
    ids, x = panel()
    print("panel",len(ids),digest(x.tolist()),flush=True)
    for s in seeds:
        validate_inputs(s)
        assert len(list(inputs(s))) == 3
        for arm in NEW:
            p = PLANS[s,arm]
            preflight(P9/str(s),p["bank"],p["tactics"])
            pair = resize(restore(P9/str(s),"init1"),p["bank"])
            assert not np.asarray(pair[0][-1])[:,:,dim(original(s,"init1")["bank"]):].any()
        print("checked",s,flush=True)


def train(st,s,arm):
    d = OUT/str(s)
    meta = d/(arm+".json")
    with locked(d/(arm+".lock")):
        if meta.exists():
            validate_stage(s,arm,load(meta))
            print("reuse",s,arm,flush=True)
            return
        assert not (OUT/"sealed.json").exists()
        old = original(s,"init1")
        p = PLANS[s,arm]
        bank,tac = p["bank"],p["tactics"]
        pre = preflight(P9/str(s),bank,tac)
        pair = resize(restore(P9/str(s),"init1"),bank)
        before = np.asarray(pair[0][-1]).copy()
        assert not before[:,:,dim(old["bank"]):].any()
        ledger = []
        for x,sched in inputs(s):
            pair,_,entry = batch(st,pair,x,bank,sched["rng"],True,tactics=tac)
            ledger.append(dict(**entry,steps=T*B,**sched))
            print("batch",s,arm,sched["batch"],entry["wins"],flush=True)
        f = meta.with_suffix(".npz")
        atomic_array(f,lambda fp:np.savez(fp,*map(np.asarray,jax.tree_util.tree_leaves(pair))))
        change = np.linalg.norm(np.asarray(pair[0][-1])-before,axis=(0,1))[:dim(bank)]
        record = dict(seed=s,name=arm,parent="init1",origin=old["model"],model=sha(f),
                      bank=bank,tactics=tac,ledger=ledger,preflight=pre,weight_update=change.tolist(),
                      usage=np.sum([v["usage"] for v in ledger],axis=0).tolist(),
                      build=BUILD,manifest=MANIFEST_SHA,T_plan_sha=p["T_plan_sha"],D_plan_sha=p["D_plan_sha"])
        validate_stage(s,arm,record)
        ct.save(meta,record)
        print("trained",s,arm,flush=True)


def freeze():
    # Seal the four endpoints over all teams once, before any fresh evaluation.
    ids, x = panel()
    stages = {}
    for s in SEEDS:
        validate_inputs(s)
        for arm,node in ARMS.items():
            d = OUT if arm in NEW else P9
            f = d/str(s)/(node+".json")
            r = load(f)
            validate_stage(s,arm,r)
            stages[f"{s}/{arm}"] = sha(f)
    with locked(OUT/"panel.lock"):
        seal = OUT/"sealed.json"
        for key,v in [("test_ids",ids), ("test",x)]:
            f = OUT/(key+".npy")
            if not f.exists():
                assert not seal.exists()
                atomic_array(f,lambda fp:np.save(fp,v))
            assert np.array_equal(np.load(f),v)
        meta = dict(stages=stages,build=BUILD,manifest=MANIFEST_SHA,p9=P9_SEAL_SHA,
                    ids=sha(OUT/"test_ids.npy"),panels=dict(id=sha(OUT/"test.npy")),
                    id_seed=ID_SEED,layout_key=LAYOUT_KEY,world_keys=WORLD_KEYS)
        if seal.exists():
            assert load(seal) == meta
        else:
            ct.save(seal,meta)
    return x,meta,sha(seal)


def evaluate(st,s,x,seal,stamp):
    for name,node in ARMS.items():
        src = (OUT if name in NEW else P9)/str(s)
        p = PLANS[s,name]
        lib,tac = p["bank"],p["tactics"]
        record = src/(node+".json")
        assert sha(record) == seal["stages"][f"{s}/{name}"]
        meta = dict(seed=s,tag="id",name=name,k=node,cfg=digest([lib,tac,node]),stamp=stamp,
                    model=load(record)["model"],panel=seal["panels"]["id"],steps=T*2*B)
        out = OUT/"held"/str(s)/(name+".json")
        f = out.with_suffix(".npz")
        with locked(out.with_suffix(".lock")):
            if out.exists():
                assert load(out) == dict(**meta,sha=sha(f))
                continue
            pair = restore(src,node)
            halves = [batch(st,pair,z,lib,key,False,tactics=tac)[1]
                      for z,key in zip(np.split(x,2),WORLD_KEYS)]
            rec = {k:np.concatenate([half[k] for half in halves],axis=1) for k in ["states","actions"]}
            atomic_array(f,lambda fp:np.savez_compressed(fp,**rec))
            check_record(f,len(x),x)
            ct.save(out,dict(**meta,sha=sha(f)))
            print("held",s,name,flush=True)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("phase",choices=["check","train","eval"])
    parser.add_argument("lane",type=int)
    parser.add_argument("lanes",type=int)
    a = parser.parse_args()
    assert 0 <= a.lane < a.lanes <= len(SEEDS)
    check_original()
    seeds = SEEDS[a.lane::a.lanes]
    if a.phase == "check":
        check(seeds)
    else:
        assert jax.default_backend() == "gpu"
        print("devices",jax.devices(),flush=True)
        if a.phase == "train":
            st = template()
            for s in seeds:
                validate_inputs(s)
                for arm in NEW:
                    train(st,s,arm)
        else:
            x,seal,stamp = freeze()
            st = template()
            for s in seeds:
                evaluate(st,s,x,seal,stamp)
    print("complete",a.phase,a.lane,flush=True)


if __name__ == "__main__":
    main()
