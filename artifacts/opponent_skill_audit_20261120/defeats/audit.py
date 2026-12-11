"""Retrospective audit of the 256 frozen split_muster development games. No training."""
from collections import Counter, defaultdict
from itertools import groupby
from pathlib import Path
from statistics import median
import gzip
import hashlib
import json
import sys

import mpyq
from s2protocol import versions

HERE = Path(__file__).resolve().parent
ART = HERE.parents[1]
BASE = ART / "vision_advance_20261120/eval"
sys.path.insert(0, str(ART / "vision_command_20261120/audit"))
from check import fired, health, option, public_threats

DECODER = versions.build(75689)
TYPES = {4:"Colossus", 73:"Zealot", 74:"Stalker"}
SIDE = {1:"ally", 2:"enemy"}


def read(path):
    return json.loads(path.read_text())


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def game(split, index, arm="split_muster"):
    path = BASE / "games" / split / arm / f"{index:03}"
    receipt = read(path / "completion.json")
    path = path / str(receipt["attempt"])
    archive = read(path / "result.json")
    assert read(path / "exit.json")["code"] == 0 and sha(path / "result.json") == receipt["sha"]
    assert sha(path / "trace.jsonl.gz") == archive["trace_sha"]
    assert sha(path / "episode.SC2Replay") == archive["archive"]["replay_sha256"]
    with gzip.open(path / "trace.jsonl.gz","rt") as stream:
        rows = [json.loads(line) for line in stream]
    ep = archive["episode"]
    assert ep["complete"] and rows[-1]["done"] and len(rows) == ep["steps"]
    assert archive["arm"] == arm and archive["split"] == split and archive["scene"] == index
    return ep, rows, path


def casualties(path):
    replay = mpyq.MPQArchive(str(path / "episode.SC2Replay"))
    units = {}
    events = []
    for ev in DECODER.decode_replay_tracker_events(replay.read_file("replay.tracker.events")):
        kind = ev["_event"]
        tag = (ev.get("m_unitTagIndex"), ev.get("m_unitTagRecycle"))
        if kind.endswith("UnitBornEvent") and ev["m_unitTypeName"].decode() in TYPES.values():
            units[tag] = (SIDE[ev["m_controlPlayerId"]], ev["m_unitTypeName"].decode())
        if kind.endswith("UnitDiedEvent") and tag in units:
            killer = units.get((ev.get("m_killerUnitTagIndex"), ev.get("m_killerUnitTagRecycle")))
            side, unit = units[tag]
            assert killer is None or killer[0] != side
            events.append(dict(loop=ev["_gameloop"], side=side, kind=unit,
                               killing_unit=killer[1] if killer else None, tag=list(tag)))
    assert Counter(side for side, _ in units.values()) == {"ally":5, "enemy":5}
    assert len(events) == len({tuple(e["tag"]) for e in events})
    groups, live = [], {"ally":5, "enemy":5}
    for loop, it in groupby(events,key=lambda event:event["loop"]):
        batch = list(it)
        for event in batch:
            live[event["side"]] -= 1
        sides = {event["side"] for event in batch}
        groups.append(dict(loop=loop, step=max(1,(loop-2+7)//8),
                           side=next(iter(sides)) if len(sides)==1 else "both",
                           remaining=live.copy(), deaths=batch))
    return groups


def public_window(row, after):
    enemies = row["visible_enemies"]
    targets = {}
    for enemy in enemies:
        ready, orders, shots = [], [], []
        for actor, unit in row["allies"].items():
            actor_id = int(actor[1:])
            if unit[4]<=8 and option(row,actor,enemy):
                ready.append(actor)
            if row["actions"][actor_id] == 6+int(enemy[1:]) and row["native"][actor_id]=="accepted":
                orders.append(actor)
                if fired(row,after,actor):
                    shots.append(actor)
        if ready or orders:
            targets[enemy] = dict(ready_in_range=ready, ordered=orders, shot_signal=shots,
                                  hp=round(sum(enemies[enemy][2:4]),2))
    return dict(step=row["step"], targets=targets, visible_enemy_count=len(enemies))


def victim_window(rows, event):
    # Tracker confirms permanent casualties. A friendly actor disappearing from
    # the public state across a whole decision interval is safely identifiable.
    i = event["step"]-1
    row, after = rows[i], rows[i+1] if i+1<len(rows) else None
    if after is None:
        return dict(step=row["step"], actors=[], scope="terminal observation unavailable")
    missing = sorted(set(row["allies"])-set(after["allies"]))
    result = []
    for actor in missing:
        threats = public_threats(row,actor)
        helpers = [a for a,u in row["allies"].items() if a!=actor and u[4]<=8
                   and any(option(row,a,e) for e in threats)]
        hits = []
        for helper in row["allies"]:
            aid = int(helper[1:])
            if helper != actor and row["actions"][aid] >= 6:
                target = "e"+str(row["actions"][aid]-6)
                if target in threats and row["native"][aid]=="accepted" and fired(row,after,helper):
                    hits.append(helper)
        result.append(dict(actor=actor, kind=TYPES[row["allies"][actor][0]], hp_before=health(row,actor),
                      visible_foes_in_reach=sorted(threats), ready_helpers_vs_these=helpers,
                      helper_shot_signals_vs_these=hits))
    return dict(step=row["step"], actors=result, scope="all friendly deaths in this eight-loop decision")


def analyze(split, index, cfg):
    ep, rows, folder = game(split,index)
    assert ep["sc2_seed"] == cfg["sc2_seed"]
    groups = casualties(folder)
    assert groups
    assert 5-groups[-1]["remaining"]["ally"] == ep["info"]["dead_allies"]
    assert 5-groups[-1]["remaining"]["enemy"] == ep["info"]["dead_enemies"]
    roster = sorted(cfg["episode_config"]["team_gen"]["ally_team"])
    layout = "surrounded" if all(p==[16.,16.] for p in cfg["episode_config"]["ally_start_positions"]["item"]) else "reflect"
    first = groups[0]
    i = first["step"]-1
    early = [public_window(rows[t], rows[t+1] if t+1<len(rows) else None) for t in range(max(0,i-3), i+1)]
    first_ally = next((g for g in groups if g["side"] in ("ally","both")),None)
    lead = [g["remaining"]["ally"]-g["remaining"]["enemy"] for g in groups]
    unrecovered = next((j for j in range(len(groups)) if max(lead[j:])<0), None)
    parity = None
    if first["side"] == "enemy":
        even = next((g for g in groups[1:] if g["remaining"]["ally"] == g["remaining"]["enemy"]
                     and g["remaining"]["ally"]>0), None)
        if even is not None:
            step, count = even["step"], even["remaining"]["ally"]
            parity = dict(loop=even["loop"],step=step,units_per_side=count,hp_difference=None)
            later_death = any(g["step"]==step and g["loop"]>even["loop"] for g in groups)
            if step<len(rows) and not later_death:
                following = rows[step]
                if len(following["allies"])==len(following["visible_enemies"])==count:
                    own, enemy = (round(sum(sum(u[2:4]) for u in following[k].values()),3)
                                  for k in ("allies","visible_enemies"))
                    parity.update(ally_hp_shield=own,enemy_hp_shield=enemy,hp_difference=round(own-enemy,3))
    detail = dict(split=split,scene=index,seed=ep["sc2_seed"],layout=layout,roster=roster,
                  outcome=ep["outcome"],steps=len(rows),first=first,second_loop_group=groups[1] if len(groups)>1 else None,
                  at_least_two_more_early_enemy=any(g["remaining"]["enemy"]-g["remaining"]["ally"]>=2
                                                   for g in groups if g["step"]<=first["step"]+4),
                  ever_led=max(lead)>0, ever_trailed=min(lead)<0, early_fire=early,
                  first_ally_victim_window=victim_window(rows,first_ally) if first_ally else None,
                  first_deficit_never_recovered=groups[unrecovered] if unrecovered is not None else None,
                  parity_after_first_kill=parity,
                  tracker_groups=groups,verified_trace_and_replay=str(folder.relative_to(ART.parent)))
    return detail


def table(games):
    table = defaultdict(Counter)
    for g in games:
        outcome=g["outcome"]
        first = g["first"]
        table["first_loop_"+first["side"]][outcome]+=1
        first_window = {d["side"] for v in g["tracker_groups"] if v["step"] == first["step"] for d in v["deaths"]}
        window = next(iter(first_window)) if len(first_window)==1 else "both"
        table["first_decision_"+window][outcome]+=1
        second = g["second_loop_group"]
        if second:
            table["first_two_"+first["side"]+"_"+second["side"]][outcome]+=1
        for value in ("ever_led","ever_trailed","at_least_two_more_early_enemy"):
            if g[value]:
                table[value][outcome]+=1
        opportunity = any(len(t["ready_in_range"])>=2 for f in g["early_fire"] for t in f["targets"].values())
        combined = any(len(t["shot_signal"])>=2 for f in g["early_fire"] for t in f["targets"].values())
        if opportunity:
            table["pre_first_death_any_two_ready_same"][outcome]+=1
            if combined:
                table["pre_first_death_any_two_ready_and_same_target_shot_in_window"][outcome]+=1
        if combined:
            table["pre_first_death_any_same_target_two_shot"][outcome]+=1
        if first["side"]=="ally" and len(first["deaths"])==1:
            victims = g["first_ally_victim_window"]["actors"]
            if len(victims)==1:
                v=victims[0]
                table["ally_first_single_victim_known"][outcome]+=1
                if len(v["visible_foes_in_reach"])>=2:
                    table["ally_first_victim_at_least_two_geometric_threats"][outcome]+=1
                if not v["ready_helpers_vs_these"]:
                    table["ally_first_victim_no_ready_cover"][outcome]+=1
                if not v["helper_shot_signals_vs_these"]:
                    table["ally_first_victim_no_observed_cover_shot"][outcome]+=1
    return table


def paired_override(index):
    old, reference, old_path = game("R",index)
    new, changed, new_path = game("R",index,"screen_refined")
    assert old["initial_state_sha256"]==new["initial_state_sha256"]
    interventions = [r for r in changed if r["actions"] != r["tactic"]["base_orders"]]
    assert len(interventions)==1
    row = interventions[0]
    i = row["step"]-1
    assert all(x["before"]==y["before"] and x["actions"]==y["actions"] for x,y in zip(reference[:i],changed[:i]))
    assert row["before"]==reference[i]["before"] and reference[i]["actions"]==row["tactic"]["base_orders"]
    actors = [f"u{a}" for a,(o,n) in enumerate(zip(reference[i]["actions"],row["actions"])) if o!=n]
    assert len(actors)==1
    actor = actors[0]
    def arm_data(ep,rows,path):
        following = rows[i+1]
        result = dict(outcome=ep["outcome"],actor_hp4=health(rows[i+4],actor),
                    team_hp4=sum(health(rows[i+4],a) for a in rows[i+4]["allies"]),
                    actor_position_next=following["allies"].get(actor,[None,None])[1],
                    fired_next={a:fired(rows[i],following,a) for a in (actor,*row["tactic"]["cover"])},
                    deaths=casualties(path))
        return result
    return dict(seed=old["sc2_seed"],scene=index,step=i+1,actor=actor,kind=TYPES[row["allies"][actor][0]],
                actor_before=row["allies"][actor],cover=row["tactic"]["cover"],target=row["tactic"]["target"],
                visible_evidence=row["tactic"]["visible_evidence"],incumbent_actions=reference[i]["actions"],
                intervention_actions=row["actions"],extra_policy_overrides_over_game=len(interventions),
                original=arm_data(old,reference,old_path),alternative=arm_data(new,changed,new_path),
                interpretation="Only one explicit change relative to the incumbent's proposal on the candidate path. Subsequent state-conditioned commands can differ.")


def dump(file,data):
    (HERE/file).write_text(json.dumps(data,ensure_ascii=False,indent=2)+"\n")


def main():
    games=[]
    for s,n in (("D1",64),("D2",64),("R",128)):
        manifest = read(BASE/"manifests"/f"{s}.json")["episodes"]
        assert len(manifest)==n
        for i,scene in enumerate(manifest,1):
            games.append(analyze(s,i,scene))
    assert len({g["seed"] for g in games})==256
    outcomes=Counter(g["outcome"] for g in games)
    assert outcomes=={"win":195,"loss":61}
    summary=dict(outcomes=outcomes, metrics=table(games), by_layout={layout:table([g for g in games if g["layout"]==layout])
                 for layout in ("reflect","surrounded")}, side_is_victim="ally/friendly or enemy which lost the unit",
                 early_window="Four decision intervals ending at the first permanent death inclusive; observations per arm depend on its path. One count per game, not per shot.",
                 cautions="One tracker loop may have multiple deaths; second means second distinct death loop. Missing next observations cannot confirm a shot by a unit that died. No individual damage attribution.",
                 fractions="Ratios are descriptive of these 256 development games and do not establish causal effects.")
    cohort={}
    for result in outcomes:
        reached=[g["parity_after_first_kill"] for g in games if g["outcome"]==result and g["parity_after_first_kill"] is not None]
        scores=[p["hp_difference"] for p in reached if p["hp_difference"] is not None]
        cohort[result]=dict(even_after_first_kill=len(reached),fully_visible_next=len(scores),
                            ally_total_hp_lower=sum(x<0 for x in scores),median_ally_minus_enemy_hp=median(scores))
    summary["first_parity_after_first_kill"] = cohort
    dump("summary.json",summary)
    losses = [g for g in games if g["outcome"]=="loss"]
    for g in losses:
        first, second = g["first"]["side"], g["second_loop_group"]["side"]
        g["loss_evidence"] = {
            "sequence": f"{first}_then_{second}",
            "ever_had_numerical_lead": g["ever_led"],
            "single_action_causal_evidence": "matched native counterfactual, see casebook.json" if
                g["seed"]==120300043 else "not established by this retrospective audit",
            "enemy_intended_target_and_damage_sources": "unknown from allied public trajectory; the killer field is last-hit attribution only",
        }
    dump("losses.json",losses)
    lookup={g["seed"]:g for g in games}
    contrasts=[lookup[s] for s in (120300049,120300097)]
    assert contrasts[0]["layout"]==contrasts[1]["layout"] and contrasts[0]["roster"]==contrasts[1]["roster"]
    dump("casebook.json",dict(one_order_counterfactuals=[paired_override(i) for i in (44,118)],
                             same_roster_same_layout_different_seeds=contrasts))
    return games


if __name__=="__main__":
    main()
