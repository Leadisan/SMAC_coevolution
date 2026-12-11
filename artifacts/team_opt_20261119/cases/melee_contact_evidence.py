"""Describe observed attack-command failures and successful controls using development files only."""
from collections import Counter
import json
import math

from dev_hooks import game, HERE


ARMS = ["split_muster", "guarded_spacing", "beam_targets", "battle_team"]


def main():
    counts = {}
    events = []
    for split, size in (("D1", 64), ("D2", 64), ("C", 128)):
        count = Counter()
        for scene in range(1, size + 1):
            rows, episode = game(split, "split_muster", scene)
            outcomes = [episode["outcome"]] + [game(split, arm, scene)[1]["outcome"] for arm in ARMS[1:]]
            common_loss = all(result == "loss" for result in outcomes)
            labels = set()
            for row, later in zip(rows, rows[1:]):
                foes = row["visible_enemies"]
                for actor, unit in row["allies"].items():
                    index = int(actor[1:])
                    old_action = row["actions"][index]
                    if (unit[0] != 73 or unit[2] <= 0 or unit[4] != 0 or old_action < 6
                            or actor not in later["allies"] or later["allies"][actor][2] <= 0):
                        continue
                    target = f"e{old_action - 6}"
                    distance = math.dist(unit[1], foes[target][1])
                    if distance < 1.5:
                        continue
                    # This geometric screen needs neither unlogged unit radii
                    # nor a strong claim about actual counterfactual damage.
                    near = [(math.dist(unit[1], enemy[1]), name) for name, enemy in foes.items()
                            if name != target and enemy[0] == 73 and row["masks"][index][6 + int(name[1:])]]
                    if not near or min(near)[0] > 1.10:
                        continue
                    near_distance, alternative = min(near)
                    following_cd = later["allies"][actor][4]
                    labels.add("seen")
                    if common_loss:
                        labels.add("common_loss")
                    if following_cd == 0:
                        labels.add("no_reset")
                        if common_loss:
                            labels.add("no_reset_common_loss")
                    else:
                        labels.add("reset")
                    events.append(dict(split=split, index=scene, seed=episode["sc2_seed"],
                                       outcomes=outcomes, branch=row["tactic"]["controller"],
                                       step=row["step"], actor=actor, old=target, alternative=alternative,
                                       target_type=foes[target][0], distance=round(distance, 3),
                                       near_distance=round(near_distance, 3),
                                       owner_hp=sum(unit[2:4]), next_owner_hp=sum(later["allies"][actor][2:4]),
                                       submitted=row["native"][index],
                                       now_cd=0, next_cd=following_cd))
                    count["frames"] += 1
                    count["frames_no_reset"] += following_cd == 0
                    count["frames_common_loss"] += common_loss
                    count["frames_common_loss_no_reset"] += common_loss and following_cd == 0
            for label in labels:
                count[f"games_{label}"] += 1
            count["games"] += 1
            count["all_common_losses"] += common_loss
        counts[split] = count
    payload = dict(arms=ARMS, counts=counts, events=events,
                   screen="Zealot ready, old target >= 1.50, mask-legal alternative Zealot <= 1.10, owner alive next frame. Distances from rounded trace coordinates. Reset means the owner fired in this interval; it does not identify the recipient. Screen counts are not candidate invocation counts.")
    (HERE / "melee_contact_evidence.json").write_text(json.dumps(payload, indent=2) + "\n")
    print(counts)


if __name__ == "__main__":
    main()
