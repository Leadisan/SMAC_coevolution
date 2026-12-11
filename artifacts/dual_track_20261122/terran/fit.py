"""Policy-tree search on first actual branch divergence; logged branch outcomes are complete paired games."""
import gzip,hashlib,json,math
from collections import Counter
from pathlib import Path
from features import features, proposed_relay
HERE=Path(__file__).resolve().parent
OLD=HERE.parents[1]/"cycle_20261122/terran"
def load(p):
    return json.loads(p.read_text())
def dump(name,data):
    (HERE/name).write_text(json.dumps(data,indent=2,ensure_ascii=False))
def frames(p):
    with gzip.open(p/"trace.json.gz","rt") as f:return json.load(f)
def all_pairs(stages):
    out=[]
    for stage in stages:
        episodes=load(OLD/"panels"/(stage+".json"))["episodes"]
        stage_dir=OLD/"games"/stage
        for i,e in enumerate(episodes,1):
            roster=e["episode_config"]["team_gen"]["ally_team"];med="medivac" in roster
            if med:
                pair=("join_line","contest_heal")
            else:
                base="support_shot" if (stage_dir/"support_shot"/f"{i:03}"/"result.json").exists() else "champ"
                if (stage_dir/"volley_return"/f"{i:03}"/"result.json").exists():alt="volley_return"
                elif roster.count("marauder")>=3:alt="deny_return"
                else:continue
                pair=(base,alt)
            d0,d1=(stage_dir/a/f"{i:03}" for a in pair)
            if any(not (d/"result.json").exists() for d in (d0,d1)):continue
            b,n=(load(d/"result.json") for d in (d0,d1))
            assert b["seed"]==n["seed"] and b["scenario"]==n["scenario"] and b["initial"]==n["initial"]
            tr,alt=(frames(d) for d in (d0,d1))
            k=next((k for k,(a,c) in enumerate(zip(tr,alt)) if a["actions"]!=c["actions"]),None)
            x=None
            for a,c in zip(tr[:k+1 if k is not None else None],alt):
                assert all(a[field]==c[field] for field in ["allies","enemies","masks"])
            if k is not None:
                x=features(tr[k],tr[k]["actions"],alt[k]["actions"])
            else:
                assert len(tr)==len(alt) and b["outcome"]==n["outcome"]
            out.append(dict(stage=stage,seed=b["seed"],arms=pair,baseline=b["outcome"],alternative=n["outcome"],net=int(n["outcome"]=="win")-int(b["outcome"]=="win"),x=x,step=k+1 if x else None))
    return out
# Enumerated, pre-run thresholds keep the tree legible and limit selection on sparse swings.
GRID={"healer":[0],"guns":[2,3,4],"marauder":[0],"hp":[.5,.75],"cooldown":[2,5],
      "target_is_armored":[0],"target_hp":[.3,.6],"relative_hits":[-2,0,2],"allies_on_target":[0,1],
      "ready_support":[0,1],"target_threats":[1,2],"actor_threats":[1,2],
      "target_distance":[3.5,5],"old_distance":[3.5,5],"changed_actors":[1]}
def fit(rows,depth=0):
    gains=sum(r["net"]==1 for r in rows);losses=sum(r["net"]==-1 for r in rows)
    value=gains-1.20*losses-.004*len(rows)-.1
    model=dict(use=value>0,n=len(rows),rescues=gains,lost=losses)
    best=max(value,0)
    if depth>=2:return best,model
    for name,thresholds in GRID.items():
        for at in thresholds:
            lo=[r for r in rows if r["x"][name]<=at];hi=[r for r in rows if r["x"][name]>at]
            if min(len(lo),len(hi))<10:continue
            a,le=fit(lo,depth+1);b,gt=fit(hi,depth+1)
            score=a+b-.65
            if score>best+1e-9:
                model=dict(feature=name,at=at,n=len(rows),le=le,gt=gt);best=score
    return best,model
def choose(t,x):
    while "feature" in t:t=t["le"] if x[t["feature"]]<=t["at"] else t["gt"]
    return t["use"]
def stats(rows,tree=None):
    active=[r for r in rows if r["x"] and (tree is None or choose(tree,r["x"]))]
    b=sum(r["baseline"]=="win" for r in rows)
    return dict(n=len(rows),raw_opportunities=sum(r["x"] is not None for r in rows),used=len(active),
                rescued=sum(r["net"]==1 for r in active),lost=sum(r["net"]==-1 for r in active),
                base=b,candidate=b+sum(r["net"] for r in active))
def witness():
    out=[]
    for p in sorted((OLD/"games/R3/join_line").glob("*/result.json")):
        r=load(p);tr=frames(p.parent);first={}
        for k,row in enumerate(tr[1:],1):
            for v,guard in [("open",False),("guard",True)]:
                m=proposed_relay(row,row["actions"],tr[k-1],guard)
                if m and v not in first:
                    actor,helper,target=m
                    ahead=tr[min(k+2,len(tr)-1)]
                    first[v]=dict(step=row["step"],actor=actor,previous_shooter=helper,target=target,
                                   prior_command=row["actions"][int(actor[1:])],actor_cd=row["allies"][actor][3],
                                   target_hp=row["enemies"][target][2],
                                   still_visible_two_steps_later=target in ahead["enemies"])
        out.append(dict(seed=r["seed"],outcome=r["outcome"],first=first))
    dump("discovery_witness.json",out)
if __name__=="__main__":
    train=all_pairs(["R1","R2","R3","R4"])
    assert len({r["seed"] for r in train})==len(train)
    score,tree=fit([r for r in train if r["x"]])
    dump("tree.json",dict(tree=tree,fit_summary=stats(train,tree),objective=score))
    dump("training_records.json",train)
    val=all_pairs(["R5"])
    assert not {r["seed"] for r in train} & {r["seed"] for r in val}
    dump("validation.json",dict(baseline_vs_ungated=stats(val),baseline_vs_tree=stats(val,tree),records=val))
    witness()
    print(tree,stats(train,tree),stats(val,tree))
