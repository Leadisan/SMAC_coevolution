"""Describe action divergence and full-game outcomes by opening (post-hoc)."""
from collections import defaultdict
import sys

from evaluate import ADVANCE, BASE, DEV, HERE, checked, previous, read, run, sha, write


def key(info):
    return str(info).lower()


def describe():
    pairs=read(HERE / "reports/development_pairs.json")[BASE]
    by_opening=defaultdict(list)
    events=defaultdict(list)
    for row in pairs:
        split, idx = row["split"],row["scene"]
        sc = read(run.manifest(split))["episodes"][idx-1]
        cfg = sc["episode_config"]
        roster=cfg["team_gen"]["ally_team"]
        layout="surrounded" if all(p==[16.,16.] for p in cfg["ally_start_positions"]["item"]) else "reflect"
        mixed="zealot" in roster and any(u!="zealot" for u in roster)
        labels=[layout, "mixed" if mixed else "homogeneous", "with_colossus" if "colossus" in roster else "no_colossus", f"zealots_{roster.count('zealot')}"]
        for label in labels: by_opening[label].append(row)
        tick=row["actual_first_divergence"]
        if tick is None:continue
        _,old=checked(split,BASE,idx,sc)
        _,new=checked(split,ADVANCE,idx,sc)
        a,b=old[tick-1],new[tick-1]
        assert a["before"]==b["before"] and a["step"]==b["step"]==tick
        phase=b["tactic"]["phase"]
        events["phase_"+phase].append(row)
        orders=b["tactic"]["visible_evidence"].get("unit_orders",{})
        stopped_ranged=[]
        advance_ranged=[]
        for actor,cmd in orders.items():
            j=int(actor[1:]); old_action=a["actions"][j]
            if cmd["role"]=="ranged" and cmd["action"] != old_action:
                if cmd["intent"]=="hold_blocked":stopped_ranged.append(actor)
                if cmd["intent"]=="advance":advance_ranged.append(actor)
        if stopped_ranged:events["any_ranged_new_hold_at_first_divergence"].append(row)
        if advance_ranged:events["any_ranged_new_advance_at_first_divergence"].append(row)
    def counts(items):
        data={}
        for k,rows in items.items():
            g=sum(r["candidate"]=="win" and r["baseline"]!="win" for r in rows)
            l=sum(r["candidate"]!="win" and r["baseline"]=="win" for r in rows)
            data[k]=dict(n=len(rows),old_wins=sum(r["baseline"]=="win" for r in rows),new_wins=sum(r["candidate"]=="win" for r in rows),gain=g,loss=l,net=g-l)
        return data
    values=dict(reuse="D1/D2/R all historical development openings. Subgroups overlap. First divergence groups are descriptive, not interventions.",by_opening=counts(by_opening),first_change=counts(events),sha256=sha(HERE/"reports/development_pairs.json"))
    write(HERE/"reports/development_subgroups.json",values)
    print(values)

if __name__=="__main__":describe()
