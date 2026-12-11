"""Audit the three precommitted 300-opening comparisons directly from native games."""
from collections import Counter, defaultdict
from math import comb, dist, sqrt
import random

from audit import (HERE, RACES, episode_layout, first_difference, manifests,
                   observation_actions, read, verify_result, write)


def confirmation_manifests(folder, target):
    candidates = [folder, *(p for p in folder.glob("*") if p.is_dir() and p.name not in
                                ("games", "tmp", "__pycache__", "locks", "arms"))]
    checked = {}
    sources = {}
    for parent in candidates:
        for path in parent.glob("*.json"):
            if path.stat().st_size > 12_000_000:
                continue
            obj = read(path)
            if not isinstance(obj,dict) or "env_args" not in obj:
                continue
            episodes = obj.get("episodes")
            if not episodes or not isinstance(episodes[0],dict):
                continue
            covered = [e for e in episodes if e.get("sc2_seed") in target and "episode_config" in e]
            if not covered:
                continue
            sources[str(path.relative_to(HERE))] = len(covered)
            for ep in covered:
                seed = ep["sc2_seed"]
                fields = ep["sha256"], episode_layout(ep)
                if seed in checked:
                    assert checked[seed] == fields
                checked[seed] = fields
    assert set(checked) == target and len(set(layout for _,layout in checked.values()))==len(target)
    return checked,sources


def win_interval(w,n):
    z = 1.95996398454
    p = w/n
    delta = z * sqrt(p*(1-p)/n + (z/(2*n))**2)
    den = 1 + z*z/n
    return [round((p + z*z/(2*n) + sign*delta)/den,6) for sign in (-1,1)]


def paired_stats(differences):
    gains = differences.count(1)
    losses = differences.count(-1)
    discordant = gains+losses
    probability = min(1.0, 2 * sum(comb(discordant,i) for i in range(min(gains,losses)+1)) / 2**discordant)
    return dict(gains=gains,lost_wins=losses,paired_exact_p=round(probability,6))


def race_report(race, params, n_per_block):
    folder = HERE/race
    starts = params["opening_blocks"]
    seeds = {s+i for s in starts for i in range(n_per_block)}
    arms = (params["baseline"],params["combined"])
    by_seed = defaultdict(dict)
    for row in read(folder/"confirmation_rows.json"):
        seed,arm = row["seed"],row["arm"]
        assert seed in seeds and arm in arms and arm not in by_seed[seed]
        by_seed[seed][arm] = row
    assert seeds == set(by_seed) and all(set(v)==set(arms) for v in by_seed.values())
    scenarios,manifest_files = confirmation_manifests(folder,seeds)
    seen_layouts = {layout for _,layout in scenarios.values()}
    older, prior_history = manifests(race)
    overlaps = set()
    for p in older + prior_history:
        obj = read(p)
        if not isinstance(obj,dict) or "env_args" not in obj:
            continue
        episodes = obj.get("episodes")
        if not episodes or not isinstance(episodes[0],dict) or "episode_config" not in episodes[0]:
            continue
        # The new confirmation manifests may live in the same panel folder as the training ones.
        if set(ep["sc2_seed"] for ep in episodes)<=seeds:
            continue
        for ep in episodes:
            if ep["sc2_seed"] in seeds or episode_layout(ep) in seen_layouts:
                overlaps.add(ep["sc2_seed"])
    assert not overlaps, overlaps
    counts = {name:Counter() for name in arms}
    turns = {}
    per_block = {}
    delta = {}
    specialist_type = {"protoss":4,"terran":54,"zerg":9}[race]
    by_opening = defaultdict(Counter)
    by_actor_type = Counter()
    changed_base_nonwins = 0
    for start in starts:
        differences = []
        w = [0,0]
        for s in range(start,start+n_per_block):
            baseline,combined = [by_seed[s][name] for name in arms]
            assert baseline["scenario"] == combined["scenario"] == scenarios[s][0]
            assert baseline["initial"] == combined["initial"]
            old,new = verify_result(folder,baseline),verify_result(folder,combined)
            d = first_difference(old,new)
            d.update(reference=baseline["outcome"],candidate=combined["outcome"])
            if d["kind"]=="same":
                assert baseline["outcome"]==combined["outcome"]
            turns[s] = d
            changed = d["kind"]=="action"
            changed_base_nonwins += int(changed and baseline["outcome"]!="win")
            if changed:
                at,_ = observation_actions(old[d["decision"]-1])
                by_actor_type.update(str(at[0][a][0]) for a in d["actors"])
            first,_ = observation_actions(old[0])
            units = list(first[0].values())
            has_specialist = any(u[0]==specialist_type for u in units)
            geometry = "spread" if max(dist(a[1],b[1]) for a in units for b in units)>6 else "compact"
            key = geometry + ("_specialist" if has_specialist else "_no_specialist")
            group = by_opening[key]
            group["openings"] += 1
            group["action_changed"] += int(changed)
            group["reference_wins"] += int(baseline["outcome"]=="win")
            group["candidate_wins"] += int(combined["outcome"]=="win")
            group["gains"] += int(combined["outcome"]=="win" and baseline["outcome"]!="win")
            group["lost_wins"] += int(combined["outcome"]!="win" and baseline["outcome"]=="win")
            for k,row in enumerate((baseline,combined)):
                counts[arms[k]][row["outcome"]] += 1
                w[k] += row["outcome"]=="win"
            differences.append(int(combined["outcome"]=="win")-int(baseline["outcome"]=="win"))
        delta[start] = differences
        per_block[start] = {"reference_wins":w[0],"candidate_wins":w[1],**paired_stats(differences)}
    n = len(seeds)
    w = counts[arms[1]]["win"]
    all_diff = [x for block in delta.values() for x in block]
    rng = random.Random(16212)
    samples = sorted(sum(sum(rng.choices(block,k=len(block))) for block in delta.values())/n
                     for _ in range(4000))
    changes = Counter(v["kind"] for v in turns.values())
    write(folder/"confirmation_first_divergences.json",turns)
    return {"unique_openings":n,"verified_native_games":n*2,"protocol_arms":arms,
            "reference":counts[arms[0]],"candidate":counts[arms[1]],"candidate_wilson95":win_interval(w,n),
            **paired_stats(all_diff),"delta_rate":round(sum(all_diff)/n,6),
            "delta_stratified_bootstrap95":[round(samples[i],6) for i in (100,3899)],
            "by_opening_type":dict(by_opening),"first_changed_actor_types":dict(by_actor_type),
            "baseline_nonwins_with_changed_actions":changed_base_nonwins,
            "upper_bound_wins_if_only_currently_changed_games_can_change":
                (counts[arms[0]]["win"] + changed_base_nonwins if set(changes)<=set(("same","action")) else None),
            "by_block":per_block,"first_diff_categories":changes,"scenario_manifests":manifest_files,
            "shared_seeds_or_layouts_with_dev_and_previous_panels":0}


if __name__=="__main__":
    spec = read(HERE/"confirmation_protocol.json")
    aliases = read(HERE/"confirmation_arm_aliases.json")
    for race,entry in aliases.items():
        if race not in RACES:
            continue
        role = entry["protocol_role"]
        assert spec["races"][race][role] == entry["provisional_name"]
        spec["races"][race][role] = entry["frozen_name"]
    summary = {r:race_report(r,spec["races"][r],spec["independent_per_block"]) for r in RACES}
    write(HERE/"confirmation_audit.json",summary)
    for race,v in summary.items():
        print(race,v["reference"],v["candidate"],v["gains"],v["lost_wins"],v["first_diff_categories"])
