"""Paired change from the first GLM plan to its one development-driven revision."""
from experiment import FIRST, SECOND, HERE, manifest, read, write
from results import checked, comparison


def compare_plans():
    records = []
    for split in ("D1","D2"):
        for i,scene in enumerate(read(manifest(split))["episodes"],1):
            original,old = checked(split,FIRST,i,scene)
            refined,new = checked(split,SECOND,i,scene)
            assert original["initial_state_sha256"] == refined["initial_state_sha256"]
            first = None
            for row,replacement in zip(old,new):
                assert (row["before"],row["masks"],row["p0"]) == (replacement["before"],replacement["masks"],replacement["p0"])
                if row["actions"] != replacement["actions"]:
                    first = row["step"]
                    break
            if first is None:
                assert len(old)==len(new) and original["outcome"] == refined["outcome"]
            records.append(dict(seed=scene["sc2_seed"],split=split,scene=i,baseline=original["outcome"],
                candidate=refined["outcome"],actual_first_divergence=first,overrides=int(first is not None)))
    summary = comparison(records)
    summary["strata"] = {s:comparison([v for v in records if v["split"]==s]) for s in ("D1","D2")}
    summary["scope"] = "Same first-development cohort used to formulate a revision; descriptive only."
    folder = HERE/"reports"/SECOND
    write(folder/"revision_vs_first_pairs.json",records)
    write(folder/"revision_vs_first.json",summary)
    print("revision vs first",summary["n"],summary["gained"],summary["lost"],summary["changed_games"])


if __name__ == "__main__":
    compare_plans()
