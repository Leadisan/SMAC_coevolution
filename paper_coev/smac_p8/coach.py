"""SMACv2 Round 8 Coach using Gemini 4N High (`agy` / `gemini-4-neon-high`).

Key upward feedback upgrades over P7:
  1. Per-stratum `skill_profiles`: exact signed logit contributions (`west/east/atk/chosen`) and action-flip counts!
  2. Per-skill `skill_loo`: exact paired leave-one-out dev win delta (`delta_near` vs `delta_far`)!
  3. Dynamic `revise_gate` inside T: narrow harmful spillover while preserving learned weights `w`.
  4. Compact library cap: <= 3 invented skills/round, <= 4 features/skill.
"""
import concurrent.futures
from features import *
from paper_coev.coev_v5.llm_driver import request

PROVIDER = "agy"
MODEL = "gemini-4-neon-high"


def obj(**kw):
    return dict(type="object", properties=kw, required=list(kw), additionalProperties=False)


def seq(v):
    return dict(type="array", items=v)


text = dict(type="string")
schema = obj(
    diagnosis=text,
    prediction=text,
    invent=seq(obj(name=text, purpose=text, gate=text, features=seq(text), reward=text)),
    revise_gate=seq(obj(name=text, gate=text)),
    route=seq(obj(name=text, scale=text)),
    priority=seq(obj(when=text, score=text)),
)

PROMPT = """Coach a real cooperative SMACv2 Protoss team between practice rounds. No tools. Maximize whole battle win rate on fresh layouts across ALL four strata (stalker_near, stalker_far, zealot_near, zealot_far), not intermediate events. Both teams have two Stalkers (ranged) and three Zealots (melee). Team starts on the west. A vanguard is isolated at x~0.45 facing two incoming opponents. Four rear allies from the west approach with variable vertical offset and distance (near: gap 7.2-9.5; far: gap > 11.0). Three additional opponents come from further east. Your decisions use ONLY a unit's own legal local observations. A pretrained recurrent transformer with a shared policy trains via full-team PPO with native reward for three total rounds, 6144 joint steps per round (12 batches x 512). Analyze successes, failures, AND per-stratum signed skill profiles + leave-one-out (LOO) deltas!

Your proposal has two independently usable parts:
D (`invent`): invent compact, genuinely useful new learnable skills (MAX 3 skills per round, MAX 4 features per skill, no quota — invent fewer or 0 if library already suffices!). Each skill has a unique name, intrinsic applicability `gate` (state only), nonempty list of <=4 action-dependent `features`, and a per-decision training `reward` ('0' allowed, avoid farmable loops). A CONTEXTUAL trainable signed coefficient `1.5 * tanh(ctx @ w)` multiplies each feature and adds to logits, where `ctx` includes own type/hp/shield/position, local team geometry (`lead, friends, ax, ay, foes, dist` — distinguishing near vs far!), and 8 dims of recurrent GRU hidden state! Coefficients start at ZERO and are learned by PPO with L2 decay. Features clipped [-1,1]. Gated rewards sum, clipped [-1,1], multiplied by 0.08 per step for PPO.

T (`route`, `revise_gate`, `priority`): a COMPLETE deployment plan over the ALREADY-existing `library` (leave all three arrays empty if `library` is empty!). T replaces `standing_tactics` during practice and deployment, so restate every entry you want to keep.
  - `revise_gate`: dynamically tighten/narrow/broaden an existing skill's `gate` expression (state only, no action vars) while KEEPING its learned weights `w`! Use `'0'` to turn off a harmful skill. ESSENTIAL for fixing near-vs-far offset: e.g. if `skill_loo` shows `delta_far > 0` and `delta_near < 0`, restrict its gate to far/isolated conditions (`lead==0 or friends==0 or ax < -0.25`)!
  - `route`: rescale an existing skill's learned logit contribution (`scale` clipped [0,2], default 1, 0 silences). Can differ by stratum/state (e.g. `where(friends>0 and ax>=-0.25, 0.25, 1.4)`).
  - `priority`: soft logit preferences (`when` state only, `score` action expr), sum clipped to [-0.85, +0.85]. Use sparingly for clean timing/arbitration without overriding learned skills.

Use Python numeric expressions only: + - * comparisons == != > < >= <=, and or not, parentheses, min(x,y) max(x,y) abs(x) sign(x) where(test,x,y). Booleans numeric. No division, dots, indexing, assignments, loops, helper variables or other functions.
ALL gate/`when` variables:
lead (1 for initial vanguard), t (zero-based step), prev (last action, -1 initially), hp shield (fractions), x y (0..1, east and north positive), stalker zealot (own flags), friends foes (visible ally/enemy counts), shoot (number of legal attack targets), ax ay (visible friends' mean relative x,y), ex ey dist (closest visible enemy relative x,y and distance), relative coords divided by sight radius, absent group=0, weak (min hp+shield of legal targets or 3), close (min legal target distance or 2).
Extra candidate-action variables (required in `features` and `priority.score`; optional in `reward`):
a (0 dead, 1 stop, 2 north, 3 south, 4 east, 5 west, 6..10 attack enemy), atk (attack flag), dx dy (cardinal move dir or 0), td tx ty th ts ranged melee (target distance, rel x/y, hp, shield, Stalker/Zealot flags for attack candidates, 0 otherwise).

Evidence packet: 32 greedy dev games (8 per stratum: stalker_near, stalker_far, zealot_near, zealot_far).
  - Per stratum: `wins`, `link` (lead within 6 tiles of ally before first loss), `joint` (same-target attack post-link), `joint_wins`, `lead_dead_by_12`, `mean_lead_hp_at_link`, `mean_first_kill_tick`, `mean_alive_at_first_kill`.
  - `examples`: 1 loss + 1 win per stratum with sparse ticks `[tick, alive, seeing, canShoot, attacking, maxSameTarget, totalVit*10, spread*100, act0..act4, gapLeadNearest, sameTargetLead, leadAlive, leadHP*100, leadShield*100, leadX*100, leadY*100, enemiesDeadAfter]`.
  - `skill_profiles` (per existing skill x stratum): `{steps, flips, chosen, west, east, atk}` — EXACT signed logit contribution on chosen/west/east/attack actions and how many steps that skill flipped the argmax action! Use signs directly (do NOT guess!).
  - `skill_loo` (per existing skill): `{delta_total, delta_near, delta_far, saved, lost}` — EXACT paired dev win impact of keeping that skill ON vs silencing it!
  - `usage`: `[active_steps, distinguishable_steps]` during training; `weights`: L2 norm per feature column.

Give a concise evidence-based diagnosis (explicitly naming any near-vs-far offset seen in `skill_loo` or `skill_profiles`) and a falsifiable prediction for the upcoming round. Output JSON only.
"""


def details(e):
    t = np.asarray(e["trace"])
    when = lambda x: int(np.flatnonzero(x)[0]) if x.any() else -1
    link = when((t[:, 0] == 5) & (t[:, 12] >= 0) & (t[:, 12] <= 6))
    joint = when((t[:, 0] == 5) & (t[:, 13] > 0) & (np.arange(len(t)) >= link)) if link >= 0 else -1
    death = when(t[:, 0] < 5)
    en_down = when(t[:, 19] > 0)
    lead_hp_link = round(float(t[link, 15] + t[link, 16]) / 200.0, 3) if link >= 0 else -1.0
    alive_at_kill = int(t[en_down, 0]) if en_down >= 0 else -1
    return dict(
        link=link,
        joint=joint,
        first_loss=death,
        enemy_down=en_down,
        lead_hp_link=lead_hp_link,
        alive_at_kill=alive_at_kill,
        win=e["win"],
        ticks=len(t),
    )


def packet(row, samples):
    pack = {}
    for role in ("stalker", "zealot"):
        for far in (False, True):
            games = [e for e in row["dev"] if e["far"] == far and e["vanguard"] == role]
            m = [details(e) for e in games]
            assert len(games) == DEV // 4, (role, far, len(games))
            hp_links = [e["lead_hp_link"] for e in m if e["lead_hp_link"] >= 0]
            kills = [e["enemy_down"] for e in m if e["enemy_down"] >= 0]
            al_kills = [e["alive_at_kill"] for e in m if e["alive_at_kill"] >= 0]
            sub = dict(
                games=len(games),
                wins=sum(e["win"] for e in m),
                link=sum(e["link"] >= 0 for e in m),
                joint=sum(e["joint"] >= 0 for e in m),
                joint_wins=sum(e["win"] for e in m if e["joint"] >= 0),
                lead_dead_by_12=sum(e["trace"][min(len(e["trace"]) - 1, 12)][14] == 0 for e in games),
                mean_lead_hp_at_link=(round(float(np.mean(hp_links)), 3) if hp_links else None),
                mean_first_kill_tick=(round(float(np.mean(kills)), 2) if kills else None),
                mean_alive_at_first_kill=(round(float(np.mean(al_kills)), 2) if al_kills else None),
            )
            if samples:
                sub["examples"] = []
                for w_flag in [0, 1]:
                    for e in [e for e in games if e["win"] == w_flag][:1]:
                        info = details(e)
                        times = sorted(
                            set(
                                [0, 2, 4, 6, 9, 12, 16, 20, 28, 40, len(e["trace"]) - 1]
                                + [info[k] for k in ("link", "joint", "first_loss", "enemy_down")]
                            )
                        )
                        sub["examples"].append(
                            dict(**info, slot=e["slot"], trace=[[tk] + e["trace"][tk] for tk in times if 0 <= tk < len(e["trace"])])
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
        library=before["bank"],
        standing_tactics=before["tactics"],
        latest_measured_round=top,
        feedback=[packet(read(path(s) / (key(a, t) + ".json")), t == top) for t in range(top + 1)],
    )


def prompt(data):
    return PROMPT + json.dumps(data, separators=(",", ":"), sort_keys=True)


def accept(data, q):
    out = dict(q, invent=[], route=[], revise_gate=[], priority=[])
    bad = []
    lib = data["library"]
    for g in ("invent", "revise_gate", "route", "priority"):
        for v in q.get(g, []):
            if g == "invent" and len(out["invent"]) >= MAX_SKILLS_PER_ROUND:
                bad.append([g, v.get("name", ""), "CapExceeded"])
                continue
            cand = dict(out, **{g: out[g] + [v]})
            try:
                if g == "invent":
                    validate(extend(lib, dict(invent=cand[g], revise=[])), blank())
                else:
                    if not lib:
                        raise ValueError("empty library")
                    validate(lib, cand)
            except Exception as ex:
                bad.append([g, v.get("name", ""), type(ex).__name__])
                continue
            out = cand
    return out, bad


def ask(s, a, r):
    k = node(a, r)
    folder = path(s) / "calls" / k
    data = build(s, a, r)
    for t in range(10):
        f = folder / ("try_%02d" % t)
        if (f / "result.json").exists() and read(f / "result.json")["status"] == "complete":
            q = read(f / "response.json")
        elif f.exists():
            continue
        else:
            try:
                q = request(prompt(data), schema, f, PROVIDER, MODEL, timeout=480)
            except Exception as e:
                print(s, k, "transport", type(e).__name__, str(e)[:120], flush=True)
                time.sleep(10 + t * 4)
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
        save(folder / "accepted.json", dict(attempt=f.name, dropped=bad, receipt=m))
        save(path(s) / "plans" / (k + ".json"), ans)
        print(
            s,
            k,
            f"inv={len(ans['invent'])} rg={len(ans['revise_gate'])} rt={len(ans['route'])} pr={len(ans['priority'])}",
            bad,
            round(time.time(), 1),
            flush=True,
        )
        return
    raise RuntimeError(str(folder))


if __name__ == "__main__":
    pending = [(s, a, r) for a, r in calls() for s in SEEDS]
    start = time.time()
    with concurrent.futures.ThreadPoolExecutor(max_workers=4) as pool:
        work = []
        while pending or work:
            assert time.time() - start < 14400
            for f in work.copy():
                if f.done():
                    f.result()
                    work.remove(f)
            for s, a, r in pending.copy():
                if not (path(s) / (key(a, r - 1) + ".json")).exists():
                    continue
                pending.remove((s, a, r))
                if not (path(s) / "plans" / (node(a, r) + ".json")).exists():
                    work.append(pool.submit(ask, s, a, r))
            time.sleep(2)
