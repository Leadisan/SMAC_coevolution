"""Inspect the incumbent's first muster release in archived spread games with a Colossus."""
import json
from math import dist
from pathlib import Path
import sys

HERE = Path(__file__).resolve().parent
ARTIFACTS = HERE.parents[2] / "artifacts"
sys.path.insert(0, str(ARTIFACTS / "vision_advance_20261120/audit"))
from behavior import action, fired, option, read_game
sys.path.insert(0, str(ARTIFACTS / "team_tactics_20261119"))
from rotation import TeamPolicy


def first_release(rows):
    # Replay only the original release predicate on recorded positions and masks.
    # No counterfactual moves are submitted. Slots and counters are set by the old controller.
    opening = TeamPolicy("rally_volley")
    for idx, row in enumerate(rows):
        allies = {a: dict(alive=True, position=u[1], weapon_cooldown_loops=u[4],
                          type={4: "colossus", 73: "zealot", 74: "stalker"}[u[0]])
                  for a, u in row["allies"].items()}
        enemies = {e: dict(effective_health=u[2] + u[3]) for e, u in row["visible_enemies"].items()}
        relations = {
            a: {e: dict(smac_attack_available=bool(row["masks"][int(a[1:])][6 + int(e[1:])]),
                        distance=dist(unit["position"], row["visible_enemies"][e][1])) for e in enemies}
            for a, unit in allies.items()
        }
        state = dict(allies=allies, visible_enemies=enemies, relations=relations, step_mul=8,
                     movement_candidates={a: {} for a in allies}, search_location=(16, 16))
        opening.act({"state": state}, row["p0"])
        if opening.phase == "combat":
            return idx
    raise ValueError("Game ended before release")


def run():
    cases = []
    for split, n in (("D1", 64), ("D2", 64), ("R", 128)):
        for scene in range(1, n + 1):
            episode, rows = read_game(split, "split_muster", scene)
            if rows[0]["tactic"]["controller"] != "muster_contact":
                continue
            if all(u[0] != 4 for u in rows[0]["allies"].values()):
                continue
            i = first_release(rows)
            row = rows[i]
            foes, allies = row["visible_enemies"], row["allies"]
            legal = sum(any(row["masks"][int(a[1:])][6:]) for a in allies)
            common = {e: [a for a, u in allies.items() if u[4] <= 8 and option(row, a, e)] for e in foes}
            after = rows[i + 1] if i + 1 < len(rows) else None
            shots = {e: [a for a in allies if action(row, a) == 6 + int(e[1:]) and
                         row["native"][int(a[1:])] == "accepted" and fired(row, after, a)] for e in foes}
            cases.append(dict(split=split, scene=scene, seed=episode["sc2_seed"], step=row["step"],
                              win=episode["outcome"] == "win", alive=len(allies), legal_actors=legal,
                              same_target_ready=common, same_target_fire=shots))
    by_legal = [c for c in cases if c["legal_actors"] >= 2]
    checks = json.loads((HERE / "validation.json").read_text())["first_muster_release"]["with_colossus"]
    assert (len(cases), len(by_legal), sum(c["alive"] == 5 for c in cases)) == (
        checks["games"], checks["attackers"], checks["all_five_on_release"])
    measures = {k: sum(any(len(actors) >= 2 for actors in c[k].values()) for c in by_legal)
                for k in ("same_target_ready", "same_target_fire")}
    evidence = dict(games=len(cases), wins=sum(c["win"] for c in cases), release_with_two_legal=len(by_legal),
                    among_two_legal=measures, cases=cases,
                    scope="Readiness uses the decision-start geometry, legal target masks and own cooldown <=8. "
                          "Fire uses accepted orders and subsequent own cooldown observations; geometry can change during the eight loops.")
    (HERE / "release_windows.json").write_text(json.dumps(evidence, separators=(",", ":")) + "\n")
    print(len(cases), len(by_legal), measures)


if __name__ == "__main__":
    run()
