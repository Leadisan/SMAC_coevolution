"""Public pre-choice features and separate post-game preference labels for the 45 paired prefixes."""
import json
from pathlib import Path
import sys

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parents[1] / "vision_advance_20261120/audit"))
from behavior import read_game, option, public_threats


def target_features(row, enemy):
    u = row["visible_enemies"][enemy]
    allies = row["allies"]
    return dict(type=u[0], hp_and_shield=u[2]+u[3],
                ready_allies_in_range=sum(v[4] <= 8 and option(row,a,enemy) for a,v in allies.items()),
                allies_in_its_weapon_range=sum(enemy in public_threats(row,a) for a in allies))


def build():
    rows = []
    for c in json.loads((HERE/"pairs.json").read_text()):
        _,trace = read_game(c["group"],"split_muster",c["scene"])
        row = trace[c["step"]-1]
        features = dict(actor_type=row["allies"][c["actor"]][0], actor_cd=row["allies"][c["actor"]][4],
                        buddy_type=row["allies"][c["buddy"]][0], buddy_cd=row["allies"][c["buddy"]][4],
                        visible_enemy_count=len(row["visible_enemies"]),
                        focus_target=target_features(row,c["focus"]), split_target=target_features(row,c["split"]))
        focus,split = c["branches"]["focus"],c["branches"]["split"]
        difference=int(focus["outcome"]=="win")-int(split["outcome"]=="win")
        label = {0:"undetermined",1:"focus",-1:"split"}[difference]
        rows.append(dict(split=c["group"],scene_seed=c["seed"],step=c["step"],state_sha256=row["before"],features=features,
                         outcome_label=label,focus_outcome=focus["outcome"],split_outcome=split["outcome"],
                         focus_fired=focus["actor_shot"],split_fired=split["actor_shot"]))
    (HERE/"training_examples.jsonl").write_text("".join(json.dumps(r)+"\n" for r in rows))


if __name__=="__main__":
    build()
