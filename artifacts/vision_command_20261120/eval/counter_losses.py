"""Compare each counterattack entry against omniscient tracker events after the battle."""
from collections import Counter
import sys

from casualties import deaths
from experiment import HERE, manifest, read, write
from results import checked


def review(arm, splits):
    events,counts = [],Counter()
    for split in splits:
        assert split in ("D1","D2","R","A","B")
        for i,scene in enumerate(read(manifest(split))["episodes"],1):
            episode,trace = checked(split,arm,i,scene)
            counters = [r for r in trace if r["tactic"].get("phase") == "counter"]
            if not counters:
                continue
            casualties = deaths(split,arm,i)
            for row in counters:
                tactic = row["tactic"]
                step = row["step"]
                first = step - tactic["visible_evidence"]["since_withdraw"]
                retreat = trace[first-1]["tactic"]
                assert 0 < first < step and retreat["phase"] == "withdraw" and retreat["owner"] == tactic["owner"]
                assert not any(r["tactic"].get("phase")=="withdraw" and r["tactic"].get("owner")==tactic["owner"]
                               for r in trace[first:step-1])
                before = [e for e in casualties if first <= e["step"] < step]
                after = [e for e in casualties if step <= e["step"]]
                had_kill = any(e["side"]=="enemy" for e in before)
                counts["enemy_loss_before_counter" if had_kill else "no_enemy_loss_before_counter"] += 1
                ally_loss = any(e["side"]=="friendly" for e in before)
                counts["friendly_loss_before_counter"] += ally_loss
                for e in before:
                    counts[e["side"]+"_deaths_before"] += 1
                alive = {side:5-sum(e["side"]==side and e["step"]<step for e in casualties) for side in ("friendly","enemy")}
                assert len(row["allies"]) == alive["friendly"]
                counts["counter_with_numerical_advantage"] += alive["friendly"]>alive["enemy"]
                counts["counter_even_numbers"] += alive["friendly"]==alive["enemy"]
                counts["counter_outnumbered"] += alive["friendly"]<alive["enemy"]
                counts["counter_events"] += 1
                events.append(dict(split=split,scene=i,seed=episode["sc2_seed"],outcome=episode["outcome"],
                    original_roster=scene["episode_config"]["team_gen"]["ally_team"],owner=tactic["owner"],
                    cover=tactic["cover"],withdraw_step=first,counter_step=step,trigger=tactic["trigger"],
                    prior_losses=before,first_subsequent_loss={side:next((e for e in after if e["side"]==side),None)
                        for side in ("friendly","enemy")},alive_at_counter=alive,visible_enemy_count=len(row["visible_enemies"])))
    write(HERE/"reports"/arm/("counter_losses_"+"_".join(splits)+".json"),dict(
        source="SC2 tracker; audit-only. Each window includes effects of the latest withdrawal action, excludes actions issued at the counter entry.",
        arm=arm,splits=splits,counts=counts,distinct_counter_scenes=len({e["seed"] for e in events}),events=events))
    print(dict(counts))


if __name__ == "__main__":
    review(sys.argv[1],sys.argv[2:])
