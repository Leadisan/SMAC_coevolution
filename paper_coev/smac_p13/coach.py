"""SMACv2 P13 Coach using GPT-6.3-Astra High (`codex` / `gpt-6.3-astra`).

Integrates:
  1. Verbatim contrastive exploration protocol (`paper_coev/p9_exchange/next_smac/exploration.txt`).
  2. Strict matched capacity: EXACTLY 2 skills x 4 features in Round 1 and Round 2 across all D arms.
  3. Pure T/D separation: T = (revise_gate, route) ONLY (NO `priority`), plus conservative LOO pruning
     guidance to avoid small-sample over-pruning.
"""
import concurrent.futures
from features import *
from paper_coev.coev_v5.llm_driver import request

PROVIDER = "codex"
MODEL = "gpt-6.3-astra"
EFFORT = "high"

EXPLORATION_TEXT = (S.parent / "p9_exchange/next_smac/exploration.txt").read_text().strip()


def obj(**kw):
    return dict(type="object", properties=kw, required=list(kw), additionalProperties=False)


def seq(v, **extra):
    return dict(type="array", items=v, **extra)


text = dict(type="string")
skill_obj = obj(
    name=text,
    purpose=text,
    gate=text,
    features=seq(text, minItems=EXACT_FEATURES_PER_SKILL, maxItems=EXACT_FEATURES_PER_SKILL),
    reward=text,
)
gate_obj = obj(name=text, gate=text)
route_obj = obj(name=text, scale=text)


def schema_for(r: int):
    if r == 1:
        return obj(
            diagnosis=text,
            prediction=text,
            invent=seq(skill_obj, minItems=EXACT_SKILLS_PER_ROUND, maxItems=EXACT_SKILLS_PER_ROUND),
        )
    if r == 2:
        return obj(
            diagnosis=text,
            prediction=text,
            invent=seq(skill_obj, minItems=EXACT_SKILLS_PER_ROUND, maxItems=EXACT_SKILLS_PER_ROUND),
            revise_gate=seq(gate_obj),
            route=seq(route_obj),
        )
    return obj(
        diagnosis=text,
        prediction=text,
        revise_gate=seq(gate_obj),
        route=seq(route_obj),
    )


PROMPT = """Coach a cooperative 5-agent Protoss team across three practice rounds in a 1+2+2 staged-contact 2s3z mirror SMACv2 encounter (2 Stalkers + 3 Zealots vs 2 Stalkers + 3 Zealots). No tools. Output compact strict JSON only. Keep `diagnosis` and `prediction` concise (<=50 words each) and each `purpose` <=28 words.

Task Mechanics (native SC2 physics at t=0, decentralized local obs only):
  - All 10 units start on the map at t=0 in a 1+2+2 staged-contact layout across 16 balanced cells:
    * 1 isolated forward vanguard (`lead == 1`, either Stalker or Zealot) starts immediately adjacent to 2 enemy frontliners (`front_stalker` = 1S+1Z or 2Z).
    * 2 early covering allies (`lead == 0`) start 7-9 units behind on one flank (`early_stalker` = 1S+1Z or 2Z).
    * 2 late reserve allies (`lead == 0`) start 11+ units behind on the opposite flank; the 3 enemy reserves approach from either the SAME side as our early covering pair or the OPPOSITE side (`reserve_same_side`).
  - No unit knows the cell label directly; every policy sees ONLY its local observation.

Architecture (strictly matched capacity + clean T/D separation, NO hand-coded `priority`):
  - `D` (`invent`, Rounds 1 & 2): output EXACTLY 2 skills per round, each with EXACTLY 4 candidate-action `features` in [-1,1] and a bounded per-step shaping `reward` in [-1,1] (scaled by 0.08 + native battle reward). PPO learns a contextual signed weight `1.5 * tanh(ctx @ w)` from ZERO (`ctx` contains own state, local geometry, and recurrent GRU state).
  - `T` (`revise_gate`, `route`, Rounds 2 & 3): COMPLETE replacement of standing deployment over ALREADY-existing `library` skills (restate every `revise_gate`/`route` you want kept active!). There is NO `priority` field: all action preferences come from learned skills `D` and their deployment `T`.
    * `revise_gate`: tighten/broaden/re-scope an existing skill's execution `gate` (state vars ONLY, NO action vars) while keeping its learned `w`. CONSERVATIVE PRUNING RULE: ONLY silence a skill (`gate = '0'`) when paired 64-game `skill_loo` shows clear, consistent harm (`delta_total <= -3` AND `lost >= saved + 3`); otherwise prefer narrowing its gate to helpful states or adjusting `route` scale.
    * `route`: scale a skill's learned logit contribution in `[0, 2]` (default 1; may depend on state/action vars).
  - Round 3 is pure tactical consolidation (`revise_gate` + `route` over all 4 learned skills) followed by full PPO team co-adaptation.

Expression Grammar: Python numeric expressions ONLY: `+ - *`, comparisons `== != > < >= <=`, `and or not`, parentheses, `min(a,b) max(a,b) abs(x) sign(x) where(cond,x,y)`. NO division `/`, NO indexing, NO helper vars, NO other functions. CAUTION: `shoot` is count of legal attack targets in range (NOT weapon cooldown); never combine `shoot == 0` with `dist <= 0.60` (Stalker) or `dist <= 0.22` (Zealot) when `foes > 0`.

State Variables (usable in `gate`, `revise_gate`, `route`, `features`, `reward`):
  `lead` (1 for initial single forward vanguard, 0 for the 4 rear units), `t` (step), `prev` (last action, -1 init), `prev_tgt_vis` (1 if previous attack target `prev>=6` is still visible/alive, else 0), `hp` `shield` (0..1), `x` `y` (0..1, east/north +), `stalker` `zealot` (own type flags), `friends` `foes` (visible counts), `shoot` (legal target count), `clump` (visible allies within radius <=0.28), `ax` `ay` (mean visible allies rel x,y), `wx` `wy` `wdist` `whp` (rel x, y, dist, hp+shield of MOST WOUNDED visible ally), `fx` `fy` (rel x, y of FRONTMOST eastmost visible ally), `ex` `ey` `dist` (closest visible enemy rel x, y, dist; dist=2 if foes==0), `weak` (min target hp+shield or 3), `close` (min target dist or 2).
Candidate-Action Variables (REQUIRED in every `features` entry; optional in `reward` & `route`; FORBIDDEN in `gate` & `revise_gate`):
  `a` (0 dead, 1 stop, 2 north, 3 south, 4 east, 5 west, 6..10 attack), `atk` (attack flag), `same_prev` (1 if candidate attack equals `prev` and `prev>=6`), `dx` `dy` (move dir or 0), `approach` (move cosine toward closest visible enemy in [-1,1]: +1 closing, -1 kiting, 0 non-move), `focus` (0..4 count of visible teammates in weapon range of candidate target), `td` `tx` `ty` `th` `ts` `ranged` `melee` (candidate target dist, rel x/y, hp, shield, Stalker, Zealot flags; 0 for non-attack).

Evidence Packet (`64` balanced dev games, `4` per cell across 16 cells, grouped into 4 strata of 16 games + marginal factor splits):
  - Per stratum (`stalker_early_s, stalker_early_zz, zealot_early_s, zealot_early_zz`): `wins`, `lead_alive_t10`, `lead_alive_t20`, `link_alive_5` (all 5 alive when rear closes within gap<=5.5 of vanguard), `mean_first_loss_tick`, `mean_first_kill_tick`.
  - `factor_wins`: exact wins out of 32 for each binary factor (`vanguard_s/z`, `early_s/zz`, `front_s/zz`, `reserve_same/opp`).
  - `skill_profiles` (per skill x stratum): `{steps, flips, tgt_flips, atk_flips, move_flips, chosen, west, east, atk}`.
  - `skill_loo` (per skill, 64 paired dev games): `{delta_total, delta_vanguard_s, delta_vanguard_z, delta_early_s, delta_early_zz, delta_front_s, delta_same_side, saved, lost}`.

""" + EXPLORATION_TEXT


def details(e):
    t = np.asarray(e["trace"], dtype=float)
    when = lambda x: int(np.flatnonzero(x)[0]) if x.any() else -1
    # trace row: [0:alive, 1:seeing, 2:canShoot, 3:attacking, 4:maxSame, 5:vit10, 6:spread100,
    #             7:leadAlive, 8:leadVit10, 9:gap, 10..14:act0..4, 15:deadEn]
    link = when((t[:, 0] == 5) & (t[:, 9] >= 0) & (t[:, 9] <= 5.5))
    death = when(t[:, 0] < 5)
    en_down = when(t[:, 15] > 0)
    lead_t10 = int(t[min(10, len(t) - 1), 7] > 0.5)
    lead_t20 = int(t[min(20, len(t) - 1), 7] > 0.5)
    return dict(
        link=link,
        first_loss=death,
        enemy_down=en_down,
        lead_alive_t10=lead_t10,
        lead_alive_t20=lead_t20,
        win=int(e["win"]),
        ticks=len(t),
    )


def packet(row, samples):
    pack = {}
    devs = row["dev"]
    pack["factor_wins_of_32"] = dict(
        vanguard_s=sum(e["win"] for e in devs if e["vanguard"] == "stalker"),
        vanguard_z=sum(e["win"] for e in devs if e["vanguard"] == "zealot"),
        early_s=sum(e["win"] for e in devs if e["early_stalker"]),
        early_zz=sum(e["win"] for e in devs if not e["early_stalker"]),
        front_s=sum(e["win"] for e in devs if e["contact_stalker"]),
        front_zz=sum(e["win"] for e in devs if not e["contact_stalker"]),
        reserve_same=sum(e["win"] for e in devs if e["reserve_same_side"]),
        reserve_opp=sum(e["win"] for e in devs if not e["reserve_same_side"]),
    )
    for role in ("stalker", "zealot"):
        for es in (True, False):
            games = [e for e in devs if e["vanguard"] == role and bool(e["early_stalker"]) == es]
            assert len(games) == DEV // 4, (role, es, len(games))
            m = [details(e) for e in games]
            losses = [x["first_loss"] for x in m if x["first_loss"] >= 0]
            kills = [x["enemy_down"] for x in m if x["enemy_down"] >= 0]
            sub = dict(
                games=len(games),
                wins=sum(x["win"] for x in m),
                lead_alive_t10=sum(x["lead_alive_t10"] for x in m),
                lead_alive_t20=sum(x["lead_alive_t20"] for x in m),
                link_alive_5=sum(x["link"] >= 0 for x in m),
                mean_first_loss_tick=(round(float(np.mean(losses)), 2) if losses else None),
                mean_first_kill_tick=(round(float(np.mean(kills)), 2) if kills else None),
            )
            if samples:
                sub["examples"] = []
                for w_flag in (0, 1):
                    cand = [e for e in games if e["win"] == w_flag]
                    for e in cand[:1]:
                        info = details(e)
                        times = sorted(
                            set(
                                [0, 4, 8, 12, 18, 26, len(e["trace"]) - 1]
                                + [info[k] for k in ("link", "first_loss", "enemy_down")]
                            )
                        )
                        sub["examples"].append(
                            dict(
                                win=info["win"],
                                front_s=int(e["contact_stalker"]),
                                reserve_same=int(e["reserve_same_side"]),
                                trace=[[tk] + e["trace"][tk] for tk in times if 0 <= tk < len(e["trace"])],
                            )
                        )
            pack[f"{role}_{'early_s' if es else 'early_zz'}"] = sub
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
        library=before["bank"],
        standing_tactics=before["tactics"],
        latest_measured_round=top,
        feedback=[packet(read(path(s) / (key(a, t) + ".json")), t == top) for t in range(top + 1)],
    )


def prompt(data):
    return PROMPT + "\n" + json.dumps(data, separators=(",", ":"), sort_keys=True)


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
            if g == "invent" and len(out["invent"]) >= EXACT_SKILLS_PER_ROUND:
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
    for t in range(30):
        f = folder / ("try_%02d" % t)
        if (f / "result.json").exists() and read(f / "result.json")["status"] == "complete":
            q = read(f / "response.json")
        elif f.exists():
            continue
        else:
            try:
                q = request(body, sch, f, PROVIDER, MODEL, timeout=960)
            except Exception as e:
                print(s, k, "transport", type(e).__name__, str(e)[:140], flush=True)
                time.sleep(8 + t * 4)
                continue
        m = read(f / "result.json")
        assert (
            m["status"] == "complete"
            and m["provider"] == PROVIDER
            and m["model_requested"] == MODEL
            and m.get("model_reported") in (MODEL, None)
            and m.get("effort") == EFFORT
            and m["returncode"] == 0
        ), m
        ans, bad = accept(data, q)
        if r in (1, 2) and len(ans["invent"]) != EXACT_SKILLS_PER_ROUND:
            # Strict capacity matching: require EXACTLY 2 valid skills x 4 features in R1 & R2
            bad.append(["invent", "", f"ExactCapacityRequired({len(ans['invent'])}!={EXACT_SKILLS_PER_ROUND})"])
            save(f / "rejected_syntax.json", dict(dropped=bad))
            time.sleep(3)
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
    with concurrent.futures.ThreadPoolExecutor(max_workers=12) as pool:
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
                if len(work) >= 12:
                    break
                pending.remove((s, a, r))
                work[(s, a, r)] = pool.submit(ask, s, a, r)
            time.sleep(2)
