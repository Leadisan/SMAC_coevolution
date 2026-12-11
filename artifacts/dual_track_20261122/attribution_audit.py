"""Score the frozen 2x2 design by matched opening, with native replay checks."""
from collections import Counter, defaultdict
from itertools import combinations
import random

from audit import HERE, RACES, first_difference, read, verify_result, write
from confirm_audit import confirmation_manifests, paired_stats, win_interval


def compare(rows, baseline, candidate, groups):
    counts = Counter(rows[s][candidate]["outcome"] for s in rows)
    by_group = []
    all_deltas = []
    gains, losses = [], []
    for start in groups:
        delta = []
        here = [s for s in sorted(rows) if 0 <= s - start < 100]
        for s in here:
            before = rows[s][baseline]["outcome"]=="win"
            after = rows[s][candidate]["outcome"]=="win"
            delta.append(int(after)-int(before))
            if after and not before:
                gains.append(s)
            if before and not after:
                losses.append(s)
        by_group.append({"wins":sum(rows[s][candidate]["outcome"]=="win" for s in here),
                         "total":len(here), **paired_stats(delta)})
        all_deltas.extend(delta)
    return {**counts, "total":len(rows), "win_wilson95":win_interval(counts["win"],len(rows)),
            "by_group":by_group,**paired_stats(all_deltas),"rescued_ids":gains,"lost_ids":losses}


def verify(race):
    root = HERE/race
    arms = read(HERE/"attribution_protocol.json")["arms"][race]
    inverse = {name:k for k,name in arms.items()}
    spec = read(HERE/"confirmation_protocol.json")
    groups = spec["races"][race]["opening_blocks"]
    size = spec["independent_per_block"]
    seeds = {start+i for start in groups for i in range(size)}
    scenarios,_ = confirmation_manifests(root,seeds)
    rows = defaultdict(dict)
    for row in read(root/"attribution_rows.json"):
        s = row["seed"]
        role = inverse[row["arm"]]
        assert s in seeds and role not in rows[s]
        rows[s][role] = row
    assert seeds == set(rows) and all(set(arms)==set(r) for r in rows.values())
    original = read(root/"confirmation_rows.json")
    for row in original:
        new = rows[row["seed"]][inverse[row["arm"]]]
        assert (root/row["result_path"]).resolve() == (root/new["result_path"]).resolve()
        assert row["outcome"]==new["outcome"]
    labels = defaultdict(Counter)
    interaction = Counter()
    delta_by_block = defaultdict(list)
    for s,panel in sorted(rows.items()):
        assert {r["scenario"] for r in panel.values()}=={scenarios[s][0]}
        assert len({r["initial"] for r in panel.values()})==1
        traces = {a:verify_result(root,row) for a,row in panel.items()}
        for a,b in combinations(arms,2):
            kind = first_difference(traces[a], traces[b])["kind"]
            if kind=="same":
                assert panel[a]["outcome"]==panel[b]["outcome"]
            labels[a+"_vs_"+b][kind] += 1
        w = {k:int(v["outcome"]=="win") for k,v in panel.items()}
        val = w["combined"]-w["new_skill"]-w["existing_tree"]+w["baseline"]
        interaction[val] += 1
        g, = [start for start in groups if 0<=s-start<size]
        delta_by_block[g].append(val)
    n = len(rows)
    rng = random.Random(18603)
    draws = sorted(sum(sum(rng.choices(block,k=len(block))) for block in delta_by_block.values())/n
                   for _ in range(4000))
    return dict(n=n,games=4*n,arms=arms,
                results={r:compare(rows,"baseline",r,groups) for r in arms},
                conditional={"add_new_skill_to_tree":compare(rows,"existing_tree","combined",groups),
                             "add_tree_to_new_skill":compare(rows,"new_skill","combined",groups)},
                action_divergence=labels,interaction_by_opening=interaction,
                interaction_net_wins=sum(k*c for k,c in interaction.items()),
                interaction_stratified_bootstrap95=[round(draws[int(x*len(draws))],6) for x in (.025,.975)])


if __name__ == "__main__":
    summary = {race:verify(race) for race in RACES}
    write(HERE/"attribution_audit.json",summary)
    for r,v in summary.items():
        print(r,[v["results"][a].get("win",0) for a in v["arms"]],v["interaction_net_wins"])
