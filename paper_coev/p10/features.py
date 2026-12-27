"""Read-only vector expressions for SMACv2 P10 with local geometry."""
import ast
import functools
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
ACTION_VARS = ("support","beside","allygap","repeat","a", "atk", "dx", "dy", "tx", "ty", "td", "th", "ts", "ranged", "melee")
PRIORITY_CLIP = 0.85
MAX_SKILLS_PER_ROUND = 3
MAX_FEATURES_PER_SKILL = 4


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
    for item in plan.get("revise", []):
        entry = lookup[item["name"]]
        entry["gate"] = item["gate"]
        entry["reward"] = item["reward"]
    for v in plan.get("invent", []):
        nm = v["name"].strip()
        if not nm or nm in lookup or not v["features"]:
            raise ValueError("new names must be unique, nonempty, with action features")
        if len(v["features"]) > MAX_FEATURES_PER_SKILL:
            raise ValueError(f"too many features ({len(v['features'])} > {MAX_FEATURES_PER_SKILL})")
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
    hp, sh, x, y, s, z, _ = o[:, :, 85:].transpose(2, 0, 1)
    vis = E[:, :, :, 4] > 0
    ally = A[:, :, :, 0]
    can = av[:, :, 6:]
    ne = vis.sum(-1)
    na = ally.sum(-1)
    ii = np.arange(n)[:, None]
    jj = np.arange(5)[None, :]
    near = E[ii, jj, np.where(vis, E[:, :, :, 1], 10).argmin(-1)]
    d = dict(
        t=t[:, None] + np.zeros_like(hp),
        prev=prev,
        hp=hp,
        shield=sh,
        x=x,
        y=y,
        stalker=s,
        zealot=z,
        friends=na,
        foes=ne,
        shoot=can.sum(-1),
        ax=A[:, :, :, 2].sum(-1) / np.maximum(na, 1),
        ay=A[:, :, :, 3].sum(-1) / np.maximum(na, 1),
        ex=near[:, :, 2],
        ey=near[:, :, 3],
        dist=near[:, :, 1],
        weak=np.where(can > 0, E[:, :, :, 4] + E[:, :, :, 5], 3).min(-1),
        close=np.where(can > 0, E[:, :, :, 1], 2).min(-1),
    )
    d = {k: v[:, :, None].astype("f") for k, v in d.items()}
    u = dict(
        a=np.arange(11, dtype="f")[None, None, :],
        atk=(np.arange(11) >= 6).astype("f")[None, None, :],
        dx=np.array([0, 0, 0, 0, 1, -1, 0, 0, 0, 0, 0], dtype="f")[None, None, :],
        dy=np.array([0, 0, 1, -1, 0, 0, 0, 0, 0, 0, 0], dtype="f")[None, None, :],
    )
    for name, j in zip(["td", "tx", "ty", "th", "ts", "ranged", "melee"], range(1, 8)):
        u[name] = np.concatenate([np.zeros((n, 5, 6), "f"), E[:, :, :, j]], 2)
    # Distances use each acting unit's own sight radius. Only visible entities contribute.
    delta=A[:,:,:,None,2:4]-E[:,:,None,:,2:4]
    gap=np.sqrt((delta**2).sum(-1))
    both=(ally[:,:,:,None]>0)&vis[:,:,None,:]
    def pad(z):return np.concatenate([np.zeros((n,5,6),'f'),np.asarray(z,'f')],axis=-1)
    u['support']=pad(((gap<.50)&both).sum(2))
    u['beside']=pad(((gap<.24)&both).sum(2))
    u['allygap']=pad(np.where(vis,np.where(both,gap,2).min(2),0))
    u['repeat']=pad((prev[:,:,None]==np.arange(6,11))&vis)
    d['pressure']=((E[:,:,:,1]<.42)&vis).sum(-1,keepdims=True).astype('f')
    d['backup']=((A[:,:,:,1]<.42)&(ally>0)).sum(-1,keepdims=True).astype('f')
    d['fragile']=np.where(ally>0,A[:,:,:,4]+A[:,:,:,5],3).min(-1,keepdims=True).astype('f')
    return d, u


def signals(lib, o, av, prev, t, lead, tactics):
    n = len(o)
    b = np.zeros((n, 5, 11, dim(lib) + 1), "f")
    w = np.zeros((n, 5, 11), "f")
    events = []
    d, u = compute(o, av, prev, t)
    d["lead"] = lead[:, :, None].astype("f")
    # Strictly local 6-dim tactical geometry vector for contextual skill gating w
    geo = np.stack(
        [
            d["lead"][..., 0],
            d["friends"][..., 0] / 4.0,
            np.clip(d["ax"][..., 0], -1.5, 1.5),
            np.clip(d["ay"][..., 0], -1.5, 1.5),
            d["foes"][..., 0] / 5.0,
            np.clip(d["dist"][..., 0], 0.0, 2.0) / 2.0,
        ],
        axis=-1,
    ).astype("f")

    if lib or tactics.get("priority"):
        inp = {**d, **u}
        routing = {p["name"]: p["scale"] for p in tactics.get("route", [])}
        revise_map = {p["name"]: p["gate"] for p in tactics.get("revise_gate", [])}
        for p in tactics.get("priority", []):
            b[..., -1] += (expr(p["when"], d) > 0) * expr(p["score"], inp)
        b[..., -1] = b[..., -1].clip(-PRIORITY_CLIP, PRIORITY_CLIP)
        j = 0
        for h in lib:
            gate_expr = revise_map.get(h["name"], h["gate"])
            g = np.broadcast_to(expr(gate_expr, d) > 0, (n, 5, 1)) & (av[:, :, :1] == 0)
            f = j
            for q in h["features"]:
                assert any(isinstance(v, ast.Name) and v.id in u for v in ast.walk(parse(q)))
                b[:, :, :, j] = g * expr(q, inp).clip(-1, 1)
                j += 1
            vv = b[:, :, :, f:j]
            if h["name"] in routing:
                vv *= expr(routing[h["name"]], inp).clip(0, 2)[..., None]
            delta = np.where(av[..., None] > 0, vv, -10).max(2) - np.where(av[..., None] > 0, vv, 10).min(2)
            events.append(np.stack([g[..., 0], (delta > 1e-6).any(-1)], -1))
            train_gate=np.broadcast_to(expr(h["gate"],d)>0,(n,5,1)) & (av[:,:,:1]==0)
            w += train_gate * expr(h["reward"], inp).clip(-1, 1)
    return b, w.clip(-1, 1), events, geo


def blank():
    return dict(route=[], revise_gate=[], priority=[])


def validate(lib, tac):
    lib_names = {v["name"] for v in lib}
    r_names = [v["name"] for v in tac.get("route", [])]
    if len(set(r_names)) != len(r_names) or not set(r_names) <= lib_names:
        raise ValueError("invalid routed skill")
    g_names = [v["name"] for v in tac.get("revise_gate", [])]
    if len(set(g_names)) != len(g_names) or not set(g_names) <= lib_names:
        raise ValueError("invalid revise_gate skill")
    for v in tac.get("revise_gate", []):
        if any(isinstance(n, ast.Name) and n.id in ACTION_VARS for n in ast.walk(parse(v["gate"]))):
            raise ValueError("revise_gate must not use action variables")
    for v in tac.get("priority", []):
        assert any(isinstance(n, ast.Name) and n.id in ACTION_VARS for n in ast.walk(parse(v["score"])))
        if any(isinstance(n, ast.Name) and n.id in ACTION_VARS for n in ast.walk(parse(v["when"]))):
            raise ValueError("priority.when must not use action variables")

    o = np.zeros((2, 5, 92), "f")
    av = np.ones((2, 5, 11), "f")
    av[:, :, 0] = 0
    signals(lib, o, av, av[:, :, 0], np.arange(2), av[:, :, 0], tac)


