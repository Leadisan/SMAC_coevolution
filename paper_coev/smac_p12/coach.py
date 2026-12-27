"""SMACv2 P12 Coach using Gemini 4N High (`agy` / `gemini-4-neon-high`).

3-Round Clean Co-Evolution Protocol:
  - Round 1 (`init1`): Discover foundational Wave-1 skills `D1` (1..3 skills).
  - Round 2 (`joint2` closed-loop / `open2` open-loop): Reorganize `D1` (`T2 = revise_gate + route`)
    AND discover downstream Wave-2 / transition skills `D2` (1..3 skills).
  - Round 3 (`113` / `103` / `open3`): Full-library Scope & Synergy Calibration (`T3 = revise_gate + route`)
    followed by full PPO team co-adaptation, ensuring ZERO uncalibrated skills enter blind evaluation.
"""
import concurrent.futures
from features import *
from paper_coev.coev_v5.llm_driver import request

PROVIDER = "agy"
MODEL = "gemini-4-neon-high"


def obj(**kw):
    return dict(type="object", properties=kw, required=list(kw), additionalProperties=False)


def seq(v, **extra):
    return dict(type="array", items=v, **extra)


text = dict(type="string")
skill_obj = obj(
    name=text,
    purpose=text,
    gate=text,
    features=seq(text, minItems=1, maxItems=4),
    reward=text,
)
gate_obj = obj(name=text, gate=text)
route_obj = obj(name=text, scale=text)


def schema_for(r: int):
    if r == 1:
        return obj(
            diagnosis=text,
            prediction=text,
            invent=seq(skill_obj, minItems=1, maxItems=2),
        )
    if r == 2:
        return obj(
            diagnosis=text,
            prediction=text,
            invent=seq(skill_obj, minItems=1, maxItems=2),
            revise_gate=seq(gate_obj),
            route=seq(route_obj),
        )
    return obj(
        diagnosis=text,
        prediction=text,
        revise_gate=seq(gate_obj),
        route=seq(route_obj),
    )


PROMPT = """Coach a cooperative 5-agent Protoss team across three practice rounds in a Two-Wave Sequential Attrition SMACv2 battle (`10gen_protoss`, unit pool `{Stalker, Zealot, Colossus}`). No tools. Output compact strict JSON only. Keep `diagnosis` and `prediction` concise (<=40 words each) and each `purpose` <=18 words.

Task Mechanics (same exogenous physics for all teams, decentralized local obs only):
  - Allies (5 units) start split: 2 exposed forward units (`lead == 1`) on the east face immediate Wave-1 contact, while 3 rear allies (`lead == 0`) start separated in the far west (`near` vs `far`).
  - An exogenous second enemy wave warps in once Wave 1 is cleared OR step `t >= WAVE2_DEADLINE`, with NO healing or reset — surviving units, remaining HP/shields, positions, and weapon cooldowns carry directly into Wave 2.
  - Prioritize bottlenecks actually observed in the measured trajectories, `skill_profiles`, and `skill_loo` rather than speculating blindly: solve current survival/engagement failures first, then adapt gates/routing and invent downstream capabilities as new stage bottlenecks and unit compositions become reachable and visible in feedback!

Architecture (clean D vs T separation, NO hand-coded action priority):
  - `D` (`invent`, Rounds 1 & 2, 1..2 compact skills/round, 1..4 features/skill): each skill defines a local state `gate`, `1..4` candidate-action `features` in [-1,1], and a bounded per-step shaping `reward` in [-1,1] (scaled by 0.08 + native battle reward; design contrastively, avoid farmable delay loops). PPO learns a contextual signed weight `1.5 * tanh(ctx @ w)` starting from ZERO (`ctx` has own state, local geometry incl. `ecol` & `clump`, and recurrent GRU state).
  - `T` (`revise_gate`, `route`, Rounds 2 & 3): COMPLETE replacement of standing deployment over ALREADY-existing `library` skills (restate every `revise_gate`/`route` you want active!).
    * `revise_gate`: tighten/broaden/split an existing skill's execution `gate` (state vars ONLY, no action vars) while keeping its learned `w`, or set `'0'` to silence a harmful skill (inspect `skill_loo` and `w1_flips` vs `w2_flips` across phases!).
    * `route`: scale a skill's learned logit contribution in `[0, 2]` (default 1; can vary by state/role/phase).
  - Round 3 is a pure tactical consolidation & co-adaptation round (`revise_gate` + `route` over all learned skills before final PPO co-adaptation).

Expression Grammar: Python numeric expressions ONLY: `+ - *`, comparisons `== != > < >= <=`, `and or not`, parentheses, `min(a,b) max(a,b) abs(x) sign(x) where(cond,x,y)`. NO division `/`, NO indexing, NO helper vars, NO other functions. CAUTION: `shoot` is count of legal targets in range (NOT weapon cooldown); never combine `shoot == 0` with `dist <= 0.60` (Stalker) or `dist <= 0.22` (Zealot) when `foes > 0`.

State Variables (usable in `gate`, `revise_gate`, `route`, `features`, `reward`):
  `lead` (1 for initial 2 forward units, 0 for 3 rear units), `t` (step), `prev` (last action, -1 init), `hp` `shield` (0..1), `x` `y` (0..1, east/north +), `stalker` `zealot` `colossus` (own type flags), `friends` `foes` (visible counts), `shoot` (legal attack target count), `ecol` (visible enemy Colossus count, >0 means Wave-2 Colossus in sight!), `clump` (visible allies within splash radius <=0.28), `ax` `ay` (mean visible allies rel x,y), `wx` `wy` `wdist` `whp` (rel x, y, dist, and hp+shield of MOST WOUNDED visible ally — fixes beneficiary binding!), `fx` `fy` (rel x, y of FRONTMOST eastmost visible ally), `ex` `ey` `dist` (closest visible enemy rel x, y, dist; dist=2 if foes==0), `weak` (min target hp+shield or 3), `close` (min target dist or 2).
Candidate-Action Variables (REQUIRED in every `features` entry; optional in `reward` & `route`; FORBIDDEN in `gate` & `revise_gate`):
  `a` (0 dead, 1 stop, 2 north, 3 south, 4 east, 5 west, 6..10 attack), `atk` (attack flag), `dx` `dy` (move dir or 0), `approach` (move cosine toward closest visible enemy in [-1,1]: +1 closing, -1 kiting, 0 non-move), `focus` (0..4 count of visible allies in weapon range of candidate target), `td` `tx` `ty` `th` `ts` `ranged` `melee` `tcol` (candidate attack target dist, rel x/y, hp, shield, Stalker, Zealot, Colossus flags; 0 for non-attack).

Evidence Packet (`32` paired dev games, `8` per stratum `stalker_near, stalker_far, zealot_near, zealot_far`):
  - Per stratum: `wins`, `w2_reach_4p` (reached Wave-2 spawn with >=4 allies alive), `w2_reach_5p`, `wins_given_w2_4p`, `losses_given_w2_4p` (Wave-2 conversion gap!), `fwd_link_alive`, `mean_hp_at_w2`, `mean_first_kill_tick`.
  - `skill_profiles` (per skill x stratum): `{steps, flips, w1_flips, w2_flips, chosen, west, east, atk, col_atk}`.
  - `skill_loo` (per skill): `{delta_total, delta_near, delta_far, delta_w2_4p, saved, lost}` — exact paired dev impact of keeping skill ON vs silencing it!
"""


def details(e):
    t = np.asarray(e["trace"])
    when = lambda x: int(np.flatnonzero(x)[0]) if x.any() else -1
    # trace row: [0:alive, 1:seeing, 2:canShoot, 3:attacking, 4:maxSame, 5:vit10, 6:spread100,
    #             7:ecolVis, 8:clumpMax, 9..13:act0..4, 14:fwdGap, 15:fwdAlive, 16:deadEn, 17:w2Spawned]
    link = when((t[:, 0] == 5) & (t[:, 14] >= 0) & (t[:, 14] <= 5.5))
    death = when(t[:, 0] < 5)
    en_down = when(t[:, 16] > 0)
    w2_t = int(e.get("w2_tick", -1))
    al_w2 = int(e.get("alive_at_w2", 0))
    return dict(
        link=link,
        first_loss=death,
        enemy_down=en_down,
        w2_tick=w2_t,
        alive_at_w2=al_w2,
        w2_4p=int(w2_t >= 0 and al_w2 >= 4),
        w2_5p=int(w2_t >= 0 and al_w2 == 5),
        hp_at_w2=float(e.get("hp_at_w2", 0.0)),
        win=int(e["win"]),
        ticks=len(t),
    )


def packet(row, samples):
    pack = {}
    for role in ("stalker", "zealot"):
        for far in (False, True):
            games = [e for e in row["dev"] if e["far"] == far and e["vanguard"] == role]
            m = [details(e) for e in games]
            assert len(games) == DEV // 4, (role, far, len(games))
            w2_4p_list = [x for x in m if x["w2_4p"]]
            kills = [x["enemy_down"] for x in m if x["enemy_down"] >= 0]
            hps = [x["hp_at_w2"] for x in m if x["w2_tick"] >= 0]
            sub = dict(
                games=len(games),
                wins=sum(x["win"] for x in m),
                w2_reach_4p=len(w2_4p_list),
                w2_reach_5p=sum(x["w2_5p"] for x in m),
                wins_given_w2_4p=sum(x["win"] for x in w2_4p_list),
                losses_given_w2_4p=sum(1 - x["win"] for x in w2_4p_list),
                fwd_link_alive=sum(x["link"] >= 0 for x in m),
                mean_hp_at_w2=(round(float(np.mean(hps)), 3) if hps else None),
                mean_first_kill_tick=(round(float(np.mean(kills)), 2) if kills else None),
            )
            if samples:
                sub["examples"] = []
                for w_flag in (0, 1):
                    cand = [e for e in games if e["win"] == w_flag]
                    # Prioritize post-Wave-2 losses so LLM sees Wave-2 bottleneck clearly when unlocked
                    cand.sort(key=lambda e: -(1 if (e.get("w2_tick", -1) >= 0 and e.get("alive_at_w2", 0) >= 4) else 0))
                    for e in cand[:1]:
                        info = details(e)
                        times = sorted(
                            set(
                                [0, 4, 8, 12, 18, 26, len(e["trace"]) - 1]
                                + [info[k] for k in ("link", "w2_tick", "first_loss", "enemy_down")]
                            )
                        )
                        sub["examples"].append(
                            dict(
                                win=info["win"],
                                w2_tick=info["w2_tick"],
                                alive_at_w2=info["alive_at_w2"],
                                trace=[[tk] + e["trace"][tk] for tk in times if 0 <= tk < len(e["trace"])],
                            )
                        )
            pack[role + ("_far" if far else "_near")] = sub
    if samples and "usage" in row:
        pack.update(
            usage=row["usage"],
            measured_names=[v["name"] for v in row["bank"]],
            weights=row["weights"],
            skill_profiles=row.get("skill_profiles", {}),
            skill_loo=row.get("skill_loo", {}),
        )
    return pack


def visible(a, r):
    return 0 if a == "open" else r - 1


def build(s, a, r):
    top = visible(a, r)
    before = read(path(s) / (key(a, r - 1) + ".json"))
    return dict(
        round_to_design=r,
        wave2_deadline=WAVE2_DEADLINE,
        library=before["bank"],
        standing_tactics=before["tactics"],
        latest_measured_round=top,
        feedback=[packet(read(path(s) / (key(a, t) + ".json")), t == top) for t in range(top + 1)],
    )


def prompt(data):
    return PROMPT.replace("WAVE2_DEADLINE", str(WAVE2_DEADLINE)) + "\n" + json.dumps(data, separators=(",", ":"), sort_keys=True)


def accept(data, q):
    r = int(data["round_to_design"])
    out = dict(
        diagnosis=q.get("diagnosis", ""),
        prediction=q.get("prediction", ""),
        invent=[],
        route=[],
        revise_gate=[],
    )
    bad = []
    lib = data["library"]
    fields = ("invent",) if r == 1 else (("invent", "revise_gate", "route") if r == 2 else ("revise_gate", "route"))
    for g in fields:
        for v in q.get(g, []):
            if g == "invent" and len(out["invent"]) >= MAX_SKILLS_PER_ROUND:
                bad.append([g, v.get("name", ""), "CapExceeded"])
                continue
            cand = dict(out, **{g: out[g] + [v]})
            try:
                if g == "invent":
                    validate(extend(lib, dict(invent=cand[g])), blank())
                else:
                    if not lib:
                        raise ValueError("empty library")
                    validate(lib, dict(route=cand["route"], revise_gate=cand["revise_gate"]))
            except Exception as ex:
                bad.append([g, v.get("name", ""), f"{type(ex).__name__}:{str(ex)[:60]}"])
                continue
            out = cand
    return out, bad


def ask(s, a, r):
    k = node(a, r)
    folder = path(s) / "calls" / k
    assert not (Z / "sealed.json").exists()
    data = build(s, a, r)
    sch = schema_for(r)
    body = prompt(data)
    for t in range(45):
        f = folder / ("try_%02d" % t)
        if (f / "result.json").exists() and read(f / "result.json")["status"] == "complete":
            q = read(f / "response.json")
        elif f.exists():
            continue
        else:
            try:
                q = request(body, sch, f, PROVIDER, MODEL, timeout=600)
            except Exception as e:
                print(s, k, "transport", type(e).__name__, str(e)[:140], flush=True)
                time.sleep(12 + t * 6)
                continue
        m = read(f / "result.json")
        assert (
            m["status"] == "complete"
            and m["provider"] == PROVIDER
            and m["model_requested"] == MODEL
            and m["model_reported"] == MODEL
            and m["returncode"] == 0
        ), m
        ans, bad = accept(data, q)
        if r in (1, 2) and not ans["invent"]:
            # Require at least 1 valid skill in invention rounds; retry if all candidates had syntax errors
            bad.append(["invent", "", "AllCandidatesRejected"])
            save(f / "rejected_syntax.json", dict(dropped=bad))
            time.sleep(4)
            continue
        save(folder / "accepted.json", dict(attempt=f.name, dropped=bad, receipt=m))
        save(path(s) / "plans" / (k + ".json"), ans)
        u = m.get("usage", {})
        print(
            s, k,
            f"inv={len(ans['invent'])} rg={len(ans['revise_gate'])} rt={len(ans['route'])}",
            f"tok={u.get('input_tokens',0)}/{u.get('output_tokens',0)}",
            bad,
            round(time.time(), 1),
            flush=True,
        )
        return
    raise RuntimeError(str(folder))


if __name__ == "__main__":
    pending = [(s, a, r) for a, r in calls() for s in SEEDS]
    start = time.time()
    with concurrent.futures.ThreadPoolExecutor(max_workers=3) as pool:
        work = {}
        while pending or work:
            assert time.time() - start < 21600
            for k_job, f in list(work.items()):
                if f.done():
                    f.result()
                    del work[k_job]
            for s, a, r in pending.copy():
                if not (path(s) / (key(a, r - 1) + ".json")).exists():
                    continue
                if (path(s) / "plans" / (node(a, r) + ".json")).exists():
                    pending.remove((s, a, r))
                    continue
                if len(work) >= 3:
                    break
                pending.remove((s, a, r))
                work[(s, a, r)] = pool.submit(ask, s, a, r)
            time.sleep(2)
