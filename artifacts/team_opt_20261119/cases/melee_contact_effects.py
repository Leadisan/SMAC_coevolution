"""First actual melee retarget on D1/D2/C. One local contrast per full native pair."""
from collections import Counter
import gzip
import hashlib
import json
from pathlib import Path
from statistics import mean, median


HERE = Path(__file__).resolve().parent
GAMES = HERE.parent / "followup/games"
COHORTS = {"D1": 64, "D2": 64, "C": 128}


def source(split, arm, index):
    location = GAMES / split / arm / f"{index:03d}"
    receipt = json.loads((location / "completion.json").read_text())
    attempt = location / str(receipt["attempt"])
    result = (attempt / "result.json").read_bytes()
    assert hashlib.sha256(result).hexdigest() == receipt["sha"]
    meta = json.loads(result)
    data = (attempt / "trace.jsonl.gz").read_bytes()
    assert hashlib.sha256(data).hexdigest() == meta["trace_sha"]
    return meta["episode"], [json.loads(line) for line in gzip.decompress(data).splitlines()]


def local(rows, start, actor, nearby):
    cd = None
    owner_died = False
    if start + 1 < len(rows):
        unit = rows[start + 1]["allies"].get(actor)
        owner_died = unit is None
        cd = unit[4] if unit else None
    hp4 = None
    if start + 4 < len(rows):
        unit = rows[start + 4]["allies"].get(actor)
        hp4 = sum(unit[2:4]) if unit else 0
    near_hp = []
    for offset in (1, 4):
        enemy = rows[start + offset]["visible_enemies"].get(nearby) if start + offset < len(rows) else None
        near_hp.append(sum(enemy[2:4]) if enemy is not None else None)
    return dict(cd1=cd, died_before_next=owner_died, hp4=hp4, nearby_visible_hp1_hp4=near_hp)


def run():
    counts = Counter()
    cohorts = {}
    cases = []
    for split, size in COHORTS.items():
        cohort = Counter()
        for index in range(1, size + 1):
            base, old = source(split, "split_muster", index)
            new, changed = source(split, "melee_contact", index)
            for key in ("sc2_seed", "initial_state_sha256", "scenario_sha256"):
                assert base[key] == new[key]
            gain = (new["outcome"] == "win") - (base["outcome"] == "win")
            cohort.update(games=1, base_wins=base["outcome"]=="win", candidate_wins=new["outcome"]=="win",
                          gained=gain==1, lost=gain==-1)
            trigger = [j for j,row in enumerate(changed) if row["tactic"]["contact"]]
            stop = trigger[0] if trigger else len(old)
            if not trigger:
                assert len(old) == len(changed) and gain == 0
            for j in range(stop + int(bool(trigger))):
                x,y=old[j],changed[j]
                assert all(x[k]==y[k] for k in ("step","before","allies","visible_enemies","masks","p0","skill","owner","target"))
                if j<stop:
                    assert x["actions"]==y["actions"] and x["native"]==y["native"]
            if not trigger:
                continue
            x,y=old[stop],changed[stop]
            meta=y["tactic"]["contact"]
            actor=meta["actor"]
            i=int(actor[1:])
            assert x["allies"][actor][0]==73 and x["allies"][actor][4]==0
            assert [a for a in range(5) if x["actions"][a]!=y["actions"][a]]==[i]
            assert x["actions"][i]==6+int(meta["original"][1:]) and y["actions"][i]==6+int(meta["nearby"][1:])
            assert x["native"][i]==y["native"][i]=="accepted"
            a,b=local(old,stop,actor,meta["nearby"]),local(changed,stop,actor,meta["nearby"])
            hp0=sum(x["allies"][actor][2:4])
            if a["hp4"] is None or b["hp4"] is None:
                hp_group="hp4_missing"
            else:
                hp_group="hp4_more" if b["hp4"]>a["hp4"] else "hp4_less" if b["hp4"]<a["hp4"] else "hp4_same"
            if a["cd1"] is None or b["cd1"] is None:
                cd_group="cd1_missing"
            else:
                cd_group=f"cd1_old{int(a['cd1']>0)}_new{int(b['cd1']>0)}"
            cohort.update(trigger_games=1, total_frames=len(trigger))
            cohort[hp_group]+=1
            cohort[cd_group]+=1
            cases.append(dict(split=split,seed=base["sc2_seed"],step=x["step"],actor=actor,original=meta["original"],
                              nearby=meta["nearby"],distances=[meta["old_distance"],meta["new_distance"]],hp0=hp0,
                              old=a,new=b,delta=gain,original_outcome=base["outcome"],new_outcome=new["outcome"],
                              interventions=len(trigger),prefix_state=x["before"]))
        cohorts[split]=cohort
        counts.update(cohort)
    diffs=[r["new"]["hp4"]-r["old"]["hp4"] for r in cases if all(r[k]["hp4"] is not None for k in ("old","new"))]
    summary=dict(counts=counts,cohorts=cohorts,mean_paired_hp4=mean(diffs) if diffs else None,
                 median_paired_hp4=median(diffs) if diffs else None,window="At step t's first accepted replacement, match identical initial state, all logged states, masks, p0 and previous joint commands through t. Compare step t+1 weapon cooldown and t+4 owner health plus shield. A dead owner has hp=0; a branch ending before t+4 is missing. The candidate continues naturally after the first divergence.",cases=cases)
    path=HERE/"melee_contact_effects.json"
    path.write_text(json.dumps(summary,indent=2)+"\n")
    print(json.dumps({k:v for k,v in summary.items() if k not in ("cases","window")}))
    for r in cases:
        if r["delta"]:
            print(r["seed"],r["step"],r["actor"],r["original"],r["nearby"],r["hp0"],r["old"],r["new"],r["delta"],r["interventions"])


if __name__=="__main__":
    run()
