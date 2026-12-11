"""A diagnostic allocation tree on a matched single-intervention outcome per opening."""
from collections import Counter
import json
from pathlib import Path

import numpy as np
from sklearn.tree import DecisionTreeRegressor, export_text


HERE = Path(__file__).resolve().parent
FEATURES = ["focus_minus_split_hp", "focus_minus_split_threatened_allies",
            "focus_minus_split_ready_allies", "actor_cooldown", "buddy_cooldown", "visible_enemies"]


def inputs(row):
    v = row["features"]
    left, right = v["focus_target"], v["split_target"]
    return [left[k]-right[k] for k in ("hp_and_shield", "allies_in_its_weapon_range", "ready_allies_in_range")] + [
        v["actor_cd"], v["buddy_cd"], v["visible_enemy_count"]]


def stats(rows):
    return dict(n=len(rows), preference=dict(Counter(r["outcome_label"] for r in rows)))


def fit():
    rows = [json.loads(l) for l in (HERE/"training_examples.jsonl").read_text().splitlines()]
    train = [r for r in rows if r["split"] in ("D1","D2")]
    test = [r for r in rows if r["split"] == "R"]
    assert len({r["scene_seed"] for r in rows}) == len(rows) == len(train)+len(test)
    delta = {"focus":1, "split":-1, "undetermined":0}
    tree = DecisionTreeRegressor(max_depth=2, min_samples_leaf=8, ccp_alpha=.001, random_state=102)
    tree.fit([inputs(r) for r in train], [delta[r["outcome_label"]] for r in train])
    train_leaf = tree.apply([inputs(r) for r in train])
    test_leaf = tree.apply([inputs(r) for r in test])
    leaves = []
    for leaf in np.unique(train_leaf):
        a = [r for r,k in zip(train,train_leaf) if k == leaf]
        b = [r for r,k in zip(test,test_leaf) if k == leaf]
        counts = [stats(sample) for sample in (a,b)]
        informative = [len(sample)-c["preference"].get("undetermined",0) for sample,c in zip((a,b),counts)]
        # Even five uniformly signed discordant pairs give two-sided exact p=.0625.
        # Passing these necessary checks would still require a fresh independent test.
        status = "unknown" if min(informative)<6 else "requires_independent_test"
        leaves.append(dict(leaf=int(leaf),training=counts[0],development_check=counts[1],status=status))
    artifact = dict(scope="Exploratory fit, constructed after paired results; R is historical development, not a blind test.",
                    label="Focus win indicator minus split win indicator. Equal outcomes yield zero and no directional preference.",
                    training=stats(train),development_check=stats(test),features=FEATURES,
                    model=dict(max_depth=2,min_samples_leaf=8,ccp_alpha=.001,actual_depth=tree.get_depth()),
                    rules=export_text(tree,feature_names=FEATURES),leaves=leaves,deploy=False,
                    fallback="Incumbent damage-budget assignment.")
    (HERE/"boundary_fit.json").write_text(json.dumps(artifact,indent=2)+"\n")
    print(artifact["training"], artifact["development_check"], [(l["leaf"],l["status"]) for l in leaves])


if __name__=="__main__":
    fit()
