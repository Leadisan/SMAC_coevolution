"""Strictly local relational DSL, exact capacity matching, and pure T/D separation for SMACv2 P13.

Key properties:
  1. Purely local relational variables:
     - `wx, wy, wdist, whp`: rel (x,y), dist, hp+shield of most wounded visible ally.
     - `fx, fy`: rel (x,y) of frontmost (eastmost) visible ally.
     - `clump`: count of visible allies within local spacing radius <= 0.28.
     - `prev_tgt_vis`: 1 if previous attack target (`prev >= 6`) is still visible/alive in local obs.
     - `same_prev`: candidate-action flag `(a == prev) & (prev >= 6)`.
     - `focus`: count of visible teammates within weapon range of candidate enemy target (0..4).
     - `approach`: move cosine toward closest visible enemy in [-1, 1].
  2. Strict matched capacity:
     - Every invention round (R1 & R2) specifies EXACTLY 2 skills x 4 features (8 feature columns),
       so `11`, `01`, `open`, `FO`, `OF` all have IDENTICAL 4-skill / 16-column capacity!
  3. Clean T/D separation:
     - `T = (revise_gate, route)` ONLY — ZERO `priority` hand-coded zero-RL action bias.
"""
import ast
import functools
import re
from core import *

FUN = {"min": np.minimum, "max": np.maximum, "abs": np.abs, "where": np.where, "sign": np.sign}
OPS = {
    ast.Add: np.add,
    ast.Sub: np.subtract,
    ast.Mult: np.multiply,
    ast.BitAnd: np.logical_and,
    ast.BitOr: np.logical_or,
    ast.Gt: np.greater,
    ast.Lt: np.less,
    ast.GtE: np.greater_equal,
    ast.LtE: np.less_equal,
    ast.Eq: np.equal,
    ast.NotEq: np.not_equal,
    ast.USub: np.negative,
    ast.Not: np.logical_not,
    ast.Invert: np.logical_not,
    ast.UAdd: np.positive,
    ast.And: np.logical_and,
    ast.Or: np.logical_or,
}
ACTION_VARS = (
    "a", "atk", "dx", "dy", "tx", "ty", "td", "th", "ts",
    "ranged", "melee", "focus", "approach", "same_prev",
)
EXACT_SKILLS_PER_ROUND = 2
EXACT_FEATURES_PER_SKILL = 4


@functools.lru_cache(None)
def parse(s):
    tr = ast.parse(s.strip(), mode="eval").body
    if sum(1 for _ in ast.walk(tr)) > 600:
        raise ValueError("split overlong expression")
    return tr


def interpret(n, d):
    E = lambda z: interpret(z, d)
    if isinstance(n, ast.Constant) and type(n.value) in (int, bool, float) and abs(n.value) <= 1e6:
        return np.float32(n.value)
    if isinstance(n, ast.Name):
        return d[n.id]
    if isinstance(n, ast.BoolOp):
        return np.asarray(functools.reduce(OPS[type(n.op)], map(E, n.values)), np.float32)
    if isinstance(n, ast.UnaryOp):
        return np.asarray(OPS[type(n.op)](E(n.operand)), np.float32)
    if isinstance(n, ast.BinOp):
        return np.asarray(OPS[type(n.op)](E(n.left), E(n.right)), np.float32)
    if isinstance(n, ast.Compare):
        a = E(n.left)
        z = True
        for op, b in zip(n.ops, n.comparators):
            b = E(b)
            z = np.logical_and(z, OPS[type(op)](a, b))
            a = b
        return np.asarray(z, dtype=np.float32)
    if isinstance(n, ast.Call) and isinstance(n.func, ast.Name) and n.func.id in FUN and not n.keywords:
        args = list(map(E, n.args))
        k = n.func.id
        if k in ("min", "max") and len(args) >= 2:
            return functools.reduce(FUN[k], args)
        if len(args) != (3 if k == "where" else 1):
            raise ValueError(k + " arity")
        return FUN[k](*args)
    raise ValueError("invalid expression: " + ast.dump(n)[:100])


def expr(s, d):
    with np.errstate(over="raise", invalid="raise"):
        v = np.asarray(interpret(parse(s), d), np.float32)
        if not np.isfinite(v).all():
            raise ValueError("nonfinite expression")
        return v


def extend(old, plan):
    bank = [dict(x) for x in old]
    lookup = {v["name"]: v for v in bank}
    for v in plan.get("invent", []):
        nm = v["name"].strip()
        if not nm or nm in lookup:
            raise ValueError("new skill names must be unique and nonempty")
        if len(v["features"]) != EXACT_FEATURES_PER_SKILL:
            raise ValueError(f"must provide exactly {EXACT_FEATURES_PER_SKILL} features per skill, got {len(v['features'])}")
        lookup[nm] = v
        bank.append(dict(v))
    return bank


def dim(bank):
    return sum(len(v["features"]) for v in bank)


def skill_slices(bank):
    out = []
    j = 0
    for h in bank:
        m = len(h["features"])
        out.append((h["name"], j, j + m))
        j += m
    return out


def compute(o, av, prev, t):
    n = o.shape[0]
    E = o[:, :, 4:49].reshape(n, 5, 5, 9)
    A = o[:, :, 49:85].reshape(n, 5, 4, 9)
    hp, sh, x, y, s, z, _col = o[:, :, 85:92].transpose(2, 0, 1)
    vis = E[:, :, :, 4] > 0
    ally = A[:, :, :, 0] > 0.5
    can = av[:, :, 6:] > 0.5
    ne = vis.sum(-1)
    na = ally.sum(-1)
    ii = np.arange(n)[:, None]
    jj = np.arange(5)[None, :]
    near = E[ii, jj, np.where(vis, E[:, :, :, 1], 10.0).argmin(-1)]

    clump = (ally & (A[:, :, :, 1] <= 0.28)).sum(-1)

    # Most wounded visible ally (tie-broken toward eastmost/frontline ally)
    ally_vit = np.where(ally, A[:, :, :, 4] + A[:, :, :, 5] - 0.01 * A[:, :, :, 2], 10.0)
    w_ally = A[ii, jj, ally_vit.argmin(-1)]
    has_a = na > 0
    wx = np.where(has_a, w_ally[:, :, 2], 0.0)
    wy = np.where(has_a, w_ally[:, :, 3], 0.0)
    wdist = np.where(has_a, w_ally[:, :, 1], 0.0)
    whp = np.where(has_a, w_ally[:, :, 4] + w_ally[:, :, 5], 2.0)

    # Frontmost (eastmost) visible ally
    f_ally = A[ii, jj, np.where(ally, A[:, :, :, 2], -10.0).argmax(-1)]
    fx = np.where(has_a, f_ally[:, :, 2], 0.0)
    fy = np.where(has_a, f_ally[:, :, 3], 0.0)

    ex = np.where(ne > 0, near[:, :, 2], 0.0)
    ey = np.where(ne > 0, near[:, :, 3], 0.0)
    edist = np.where(ne > 0, near[:, :, 1], 2.0)

    # Strictly local check: is our previous attack target (prev >= 6) still visible & alive?
    prev_i = np.rint(prev).astype(int)
    prev_is_atk = prev_i >= 6
    prev_slot = np.clip(prev_i - 6, 0, 4)
    prev_tgt_vis = (prev_is_atk & vis[ii, jj, prev_slot]).astype("f")

    d = dict(
        t=t[:, None] + np.zeros_like(hp),
        prev=prev,
        prev_tgt_vis=prev_tgt_vis,
        hp=hp,
        shield=sh,
        x=x,
        y=y,
        stalker=s,
        zealot=z,
        friends=na,
        foes=ne,
        shoot=can.sum(-1),
        clump=clump,
        ax=np.where(has_a, (A[:, :, :, 2] * ally).sum(-1) / np.maximum(na, 1), 0.0),
        ay=np.where(has_a, (A[:, :, :, 3] * ally).sum(-1) / np.maximum(na, 1), 0.0),
        wx=wx,
        wy=wy,
        wdist=wdist,
        whp=whp,
        fx=fx,
        fy=fy,
        ex=ex,
        ey=ey,
        dist=edist,
        weak=np.where(can, E[:, :, :, 4] + E[:, :, :, 5], 3.0).min(-1),
        close=np.where(can, E[:, :, :, 1], 2.0).min(-1),
    )
    d = {k: v[:, :, None].astype("f") for k, v in d.items()}

    dx = np.array([0, 0, 0, 0, 1, -1, 0, 0, 0, 0, 0], dtype="f")[None, None, :]
    dy = np.array([0, 0, 1, -1, 0, 0, 0, 0, 0, 0, 0], dtype="f")[None, None, :]
    en_norm = np.maximum(np.sqrt(ex * ex + ey * ey), 1e-3)[:, :, None]
    approach = np.where(ne[:, :, None] > 0, (dx * ex[:, :, None] + dy * ey[:, :, None]) / en_norm, 0.0).astype("f")

    # Local estimate of how many visible teammates are currently in weapon range of candidate target e
    d_ae = np.sqrt(
        (E[:, :, None, :, 2] - A[:, :, :, None, 2]) ** 2
        + (E[:, :, None, :, 3] - A[:, :, :, None, 3]) ** 2
    )
    ally_rng = 0.67 * A[:, :, :, 6] + 0.25 * A[:, :, :, 7] + 0.78 * A[:, :, :, 8]
    in_rng = ally[:, :, :, None] & vis[:, :, None, :] & (d_ae <= ally_rng[:, :, :, None])
    focus_e = in_rng.sum(axis=2).astype("f")

    a_grid = np.arange(11, dtype="f")[None, None, :]
    same_prev = ((a_grid >= 6.0) & (a_grid == prev[:, :, None])).astype("f")

    u = dict(
        a=a_grid,
        atk=(np.arange(11) >= 6).astype("f")[None, None, :],
        dx=dx,
        dy=dy,
        approach=approach,
        same_prev=same_prev,
        focus=np.concatenate([np.zeros((n, 5, 6), "f"), focus_e], 2),
    )
    for name, j in zip(["td", "tx", "ty", "th", "ts", "ranged", "melee"], range(1, 8)):
        u[name] = np.concatenate([np.zeros((n, 5, 6), "f"), E[:, :, :, j]], 2)
    return d, u


def signals(lib, o, av, prev, t, lead, tactics):
    n = len(o)
    b = np.zeros((n, 5, 11, dim(lib)), "f")
    w = np.zeros((n, 5, 11), "f")
    events = []
    d, u = compute(o, av, prev, t)
    d["lead"] = lead[:, :, None].astype("f")

    # Strictly local 8-dim tactical geometry vector for contextual skill gating w (CTX_DIM = 24)
    geo = np.stack(
        [
            d["lead"][..., 0],
            d["friends"][..., 0] / 4.0,
            np.clip(d["ax"][..., 0], -1.5, 1.5),
            np.clip(d["ay"][..., 0], -1.5, 1.5),
            d["foes"][..., 0] / 5.0,
            np.clip(d["dist"][..., 0], 0.0, 2.0) / 2.0,
            np.clip(d["whp"][..., 0], 0.0, 2.0) / 2.0,
            d["clump"][..., 0] / 4.0,
        ],
        axis=-1,
    ).astype("f")

    if lib:
        inp = {**d, **u}
        routing = {p["name"]: p["scale"] for p in tactics.get("route", [])}
        revise_map = {p["name"]: p["gate"] for p in tactics.get("revise_gate", [])}
        j = 0
        for h in lib:
            gate_expr = revise_map.get(h["name"], h["gate"])
            g = np.broadcast_to(expr(gate_expr, d) > 0, (n, 5, 1)) & (av[:, :, :1] == 0)
            f = j
            for q in h["features"]:
                if not any(isinstance(v, ast.Name) and v.id in ACTION_VARS for v in ast.walk(parse(q))):
                    raise ValueError(f"feature must depend on candidate action variable: {q}")
                b[:, :, :, j] = g * expr(q, inp).clip(-1, 1)
                j += 1
            vv = b[:, :, :, f:j]
            if h["name"] in routing:
                vv *= expr(routing[h["name"]], inp).clip(0, 2)[..., None]
            delta = np.where(av[..., None] > 0, vv, -10).max(2) - np.where(av[..., None] > 0, vv, 10).min(2)
            events.append(np.stack([g[..., 0], (delta > 1e-6).any(-1)], -1))
            train_gate = np.broadcast_to(expr(h["gate"], d) > 0, (n, 5, 1)) & (av[:, :, :1] == 0)
            w += train_gate * expr(h["reward"], inp).clip(-1, 1)
    return b, w.clip(-1, 1), events, geo


def blank():
    return dict(route=[], revise_gate=[])


def impossible(expr_str):
    terms = []

    def _collect(n):
        if isinstance(n, ast.BoolOp) and isinstance(n.op, ast.And):
            for part in n.values:
                _collect(part)
        else:
            terms.append(ast.unparse(n).replace(" ", ""))

    _collect(parse(expr_str))
    if not any(t in terms for t in ("shoot==0", "notshoot", "shoot<=0", "shoot<1")):
        return False
    if not any(t in terms for t in ("foes>0", "foes>=1", "foes", "foes!=0")):
        return False
    limit = 0.60 if any(t in terms for t in ("stalker", "stalker==1", "zealot==0")) else 0.2222
    return any(float(m[1]) <= limit for t in terms if (m := re.fullmatch(r"dist<=?([0-9.]+)", t)))


def validate(lib, tac):
    if set(tac.keys()) - {"route", "revise_gate"}:
        raise ValueError(f"T only allows route and revise_gate (NO priority), got {list(tac.keys())}")
    lib_names = {v["name"] for v in lib}
    r_names = [v["name"] for v in tac.get("route", [])]
    if len(set(r_names)) != len(r_names) or not set(r_names) <= lib_names:
        raise ValueError("invalid routed skill")
    g_names = [v["name"] for v in tac.get("revise_gate", [])]
    if len(set(g_names)) != len(g_names) or not set(g_names) <= lib_names:
        raise ValueError("invalid revise_gate skill")
    for h in lib:
        if len(h["features"]) != EXACT_FEATURES_PER_SKILL:
            raise ValueError(f"skill {h['name']} must have exactly {EXACT_FEATURES_PER_SKILL} features")
        if any(isinstance(n, ast.Name) and n.id in ACTION_VARS for n in ast.walk(parse(h["gate"]))):
            raise ValueError(f"gate must not use action variables: {h['gate']}")
        if impossible(h["gate"]):
            raise ValueError(f"impossible shoot==0 gate inside weapon range: {h['gate']}")
    for v in tac.get("revise_gate", []):
        if any(isinstance(n, ast.Name) and n.id in ACTION_VARS for n in ast.walk(parse(v["gate"]))):
            raise ValueError("revise_gate must not use action variables")
        if impossible(v["gate"]):
            raise ValueError(f"impossible shoot==0 revise_gate: {v['gate']}")

    o = np.zeros((2, 5, 92), "f")
    av = np.ones((2, 5, 11), "f")
    av[:, :, 0] = 0
    signals(lib, o, av, av[:, :, 0], np.arange(2), av[:, :, 0] > 0.5, tac)


def decision(s, a, r, prev):
    if a == "ppo":
        return [], blank()
    if a == "00" and r > 1:
        return [dict(x) for x in prev["bank"]], dict(prev["tactics"])
    if a == "01" and r == 3:
        return [dict(x) for x in prev["bank"]], dict(prev["tactics"])
    if r == 2 and a in ("FO", "OF"):
        # Clean cross-exchange at Round 2 (ZERO extra LLM calls, 100% matched capacity!)
        # FO: Feedback T (joint2) + Open D (open2); OF: Open T (open2) + Feedback D (joint2)
        p_fb = read(path(s) / "plans/joint2.json")
        p_op = read(path(s) / "plans/open2.json")
        t_src = p_fb if a == "FO" else p_op
        d_src = p_op if a == "FO" else p_fb
        lib = extend(prev["bank"], dict(invent=d_src.get("invent", [])))
        tac = {k: list(t_src.get(k, [])) for k in ("route", "revise_gate")}
        validate(lib, tac)
        return lib, tac

    plan = read(path(s) / "plans" / (node(a, r) + ".json"))
    t_on, d_on = bits(a, r)
    lib = extend(prev["bank"], dict(invent=plan.get("invent", []) if d_on else []))
    if t_on:
        tac = {k: list(plan.get(k, [])) for k in ("route", "revise_gate")}
    else:
        tac = dict(
            route=list(prev["tactics"].get("route", [])),
            revise_gate=list(prev["tactics"].get("revise_gate", [])),
        )
    validate(lib, tac)
    return lib, tac
