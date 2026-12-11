"""Pair one focus-vs-split target order on the same native game prefix."""
from concurrent.futures import ThreadPoolExecutor
from itertools import permutations
from pathlib import Path
import hashlib
import json
import os
import subprocess
import sys

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
ART = ROOT / "artifacts"
HIST = ART / "vision_advance_20261120/eval"
sys.path.insert(0, str(ART / "vision_advance_20261120/audit"))
from behavior import read_game, option, action


def read(path):
    return json.loads(path.read_text())


def save(path, obj):
    path.write_text(json.dumps(obj, ensure_ascii=False, indent=2) + "\n")


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def opportunity(rows):
    for row in rows:
        units, enemies = row["allies"], row["visible_enemies"]
        if len(units) != 5:
            continue
        shooters = []
        for actor, unit in units.items():
            target = f"e{action(row, actor) - 6}"
            if unit[4] <= 8 and option(row, actor, target):
                shooters.append(actor)
        if len(shooters) != 2 or any(units[a][0] == 4 for a in shooters):
            continue
        for actor, buddy in permutations(sorted(shooters)):
            focus = f"e{action(row, buddy) - 6}"
            if not option(row, actor, focus):
                continue
            alternatives = [e for e in enemies if e != focus and option(row, actor, e)]
            if not alternatives:
                continue
            original = f"e{action(row, actor) - 6}"
            split = (original if original != focus else
                     min(alternatives, key=lambda e: (sum(enemies[e][2:4]), e)))
            return dict(step=row["step"], actor=actor, buddy=buddy, focus=focus, split=split,
                        original="focus" if original == focus else "split")
    return None


def prepare():
    cases = []
    for group in ("D1", "D2", "R"):
        for scene in range(1, 25):
            ep, trace = read_game(group, "split_muster", scene)
            window = opportunity(trace)
            if window:
                cases.append(dict(group=group, scene=scene, seed=ep["sc2_seed"], **window))
    save(HERE / "protocol.json", dict(surveyed=72, selection="First 24 scenes of each known D1,D2,R split. "
         "First eligible observation with five live allies, exactly two ready in-range issued shots, "
         "both single-target units, one shooter can choose between joining the buddy and a different enemy. "
         "If incumbent already split, preserve its alternative. No selection on outcome. Change just that "
         "shooter's target on one decision; all subsequent decisions use the identical incumbent.",
         sources={str(p.relative_to(ROOT)):sha(p) for p in (Path(__file__), HIST/"arms/split_muster.json",
                  *(HIST/f"manifests/{s}.json" for s in ("D1","D2","R")))}, cases=cases))
    print(len(cases), "eligible openings", flush=True)


def run_one(idx, arm, folder):
    sys.path[:0] = [str(ART / "team_tactics_20261119"), str(ART / "team_tactics_20261119/eval"),
                    str(ART / "route_return_v2_20261119/evaluation")]
    from evaluate import previous_helpers
    prior = previous_helpers().prior
    sys.path.insert(0, str(ART / "timing_cycle_20261119/runtime"))
    from timing_runtime import CONTRACT, make_policy, checksum, clean
    from team_match import TeamMatch
    from split_muster import TeamPolicy
    protocol = read(HERE / "protocol.json")
    for name, digest in {**protocol["sources"], **read(HIST / "arms/split_muster.json")["sources"]}.items():
        assert sha(ROOT/name) == digest
    c = protocol["cases"][idx]
    manifest = read(HIST / f"manifests/{c['group']}.json")
    scene = manifest["episodes"][c["scene"]-1]
    ep, trace = read_game(c["group"], "split_muster", c["scene"])
    actor, buddy = c["actor"], c["buddy"]
    class Override(TeamPolicy):
        def __init__(self):
            super().__init__("split_muster")
            self.age = 0
        def act(self, payload, base_actions):
            self.age += 1
            orders = super().act(payload, base_actions)
            if self.age == c["step"]:
                state = payload["state"]
                for a, e in ((actor,c[arm]), (buddy,c["focus"])):
                    rel = state["relations"][a][e]
                    assert rel["smac_attack_available"] and rel["in_weapon_range"]
                    assert state["allies"][a]["weapon_cooldown_loops"] <= 8
                assert orders == trace[self.age-1]["actions"]
                orders[int(actor[1:])] = 6 + int(c[arm][1:])
            return orders
    match = TeamMatch(scene, manifest["env_args"], folder, read(CONTRACT), make_policy("K1"),
                      plan="injured", rng_seed=c["seed"])
    match.team = Override()
    seen = {}
    try:
        assert ep["initial_state_sha256"] == match.initial_state_sha256
        while not match.done:
            t = match.steps+1
            before = match.payload["state"]
            if t == c["step"]:
                manager = match.manager
                outer = {k:v for k,v in vars(manager).items() if k not in ("manager","commit_final_actions")}
                controller = match.team.controller
                if controller is None:
                    team_memory = None
                elif hasattr(controller, "muster"):
                    team_memory = [vars(controller.muster),vars(controller.combat)]
                else:
                    team_memory = vars(controller)
                seen["memory"] = checksum(clean([outer,vars(manager.manager),match.policy.base.hidden.tolist(),
                    match.option,match.accepted_move,match.previous,match.previous_public,team_memory,match.rng.bit_generator.state]))
            row,_ = match.step()
            if t <= c["step"] or arm == c["original"]:
                ref = trace[t-1]
                assert (row["before_sha256"], row["p0"], row["masks"]) == (ref["before"],ref["p0"],ref["masks"])
                expected = ref["actions"].copy()
                if t == c["step"]:
                    expected[int(actor[1:])] = 6 + int(c[arm][1:])
                assert row["actions"] == expected
            assert not row["observation_errors"] and all(mask[a] for mask,a in zip(row["masks"],row["actions"]))
            after = match.payload["state"]
            if t == c["step"]:
                seen["actor_shot"] = (after["allies"][actor]["alive"] and after["allies"][actor]["weapon_cooldown_loops"]
                                      > max(0,before["allies"][actor]["weapon_cooldown_loops"]-8)+.25)
                seen["orders"] = row["actions"]
            if t == c["step"]+3:
                seen["friendly_hp4"] = sum(u["effective_health"] for u in after["allies"].values() if u["alive"])
        result = match.finish(folder/"episode.SC2Replay")
        assert result["complete"] and result["balance_audit"]["passed"]
        assert prior.verify_replay(folder/"episode.SC2Replay",result["steps"])["replay_sha256"] == result["replay_sha256"]
        if arm == c["original"]:
            assert (result["outcome"],result["steps"]) == (ep["outcome"],ep["steps"])
        save(folder/"result.json",dict(**seen,outcome=result["outcome"],steps=result["steps"],
             seed=c["seed"],replay_sha=result["replay_sha256"]))
    finally:
        match.close()


def location(c, arm):
    return HERE / "games" / str(c["seed"]) / arm


def dispatch(job):
    idx,c,arm = job
    base = location(c, arm)
    if (base/"completed.json").exists():
        return
    for attempt in range(1,6):
        folder=base/str(attempt)
        if folder.exists():
            continue
        folder.mkdir(parents=True)
        env=dict(os.environ, SC2PATH=str(ROOT/"StarCraftII"), OPENBLAS_NUM_THREADS="1", OMP_NUM_THREADS="1",
                 MKL_NUM_THREADS="1", PYTHONDONTWRITEBYTECODE="1")
        with (folder/"log").open("x") as out:
            p=subprocess.run([sys.executable,str(Path(__file__).resolve()),"one",str(idx),arm,str(folder)],
                             cwd=ROOT,stdout=out,stderr=subprocess.STDOUT,env=env)
        if p.returncode==0:
            save(base/"completed.json",dict(attempt=attempt,sha=sha(folder/"result.json")))
            return
        tail=(folder/"log").read_text(errors="replace")[-2500:]
        if not any(e in tail.lower() for e in ("socket","port","timed out","connection","sc2 instance already exited")):
            raise RuntimeError(tail)
    raise RuntimeError(str(base))


def batch():
    cases=read(HERE/"protocol.json")["cases"]
    with ThreadPoolExecutor(max_workers=10) as pool:
        list(pool.map(dispatch,[(i,c,arm) for i,c in enumerate(cases) for arm in ("focus","split")]))
    pairs=[]
    for c in cases:
        r={}
        for arm in ("focus","split"):
            base=location(c,arm)
            rc=read(base/"completed.json")
            result=base/str(rc["attempt"])/"result.json"
            assert sha(result)==rc["sha"]
            r[arm]=read(result)
        assert r["focus"]["memory"]==r["split"]["memory"]
        assert sum(x!=y for x,y in zip(r["focus"]["orders"],r["split"]["orders"]))==1
        pairs.append(dict(**c,branches=r))
    save(HERE/"pairs.json",pairs)
    win=lambda p,a:p["branches"][a]["outcome"]=="win"
    summary=dict(surveyed=72, pairs=len(pairs), focus_wins=sum(win(p,"focus") for p in pairs),
                 split_wins=sum(win(p,"split") for p in pairs),
                 focus_only=sum(win(p,"focus") and not win(p,"split") for p in pairs),
                 split_only=sum(win(p,"split") and not win(p,"focus") for p in pairs),
                 focus_shots=sum(p["branches"]["focus"]["actor_shot"] for p in pairs),
                 split_shots=sum(p["branches"]["split"]["actor_shot"] for p in pairs))
    save(HERE/"summary.json",summary)
    print(summary,flush=True)


if __name__=="__main__":
    op,*args=sys.argv[1:]
    if op=="one":
        run_one(int(args[0]), args[1], Path(args[2]))
    else:
        {"prepare":prepare,"batch":batch}[op]()
