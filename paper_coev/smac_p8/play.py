from features import *
from vec import StrictVec
from paper_coev.coev_v41.networks_v41 import load_v41_model
import torch
import torch.nn.functional as F

torch.set_num_threads(1)
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")


def tensor(x, dev=None):
    return torch.as_tensor(x, device=(device if dev is None else dev), dtype=torch.float32)


def new(s, k, lib, dev=None):
    dv = device if dev is None else dev
    net, _ = load_v41_model(ck(s), dv)
    w = torch.zeros(CTX_DIM, dim(lib), device=dv)
    if k != "base":
        data = torch.load(path(s) / (k + ".pt"), map_location=dv, weights_only=False)
        net.load_state_dict(data["net"])
        old_w = data["w"]
        w[:, : old_w.shape[1]] = old_w
    return net, torch.nn.Parameter(w)


def actor(net, w, x, u, av, h, mask=None, geo=None, return_skill_logits=False):
    captured = {}

    def _hook(_mod, _inp, out):
        captured["gru"] = out

    handle = net.actor_ln_gru.register_forward_hook(_hook)
    try:
        l, h_next = net._encode_actor(x, h, mask)
    finally:
        handle.remove()

    gru_out = captured["gru"]
    contrib = None
    if w.shape[1]:
        assert geo is not None
        obs = x[..., 85:92]
        ctx = torch.cat([torch.ones_like(x[..., :1]), obs, geo, gru_out[..., :8].detach()], -1)
        assert ctx.shape[-1] == w.shape[0], (ctx.shape, w.shape)
        coef = 1.5 * torch.tanh(ctx @ w)
        if return_skill_logits:
            contrib = coef.unsqueeze(2) * u[..., :-1]  # [T, B, 11, F]
            l = l + contrib.sum(-1)
        else:
            l = l + torch.einsum("tbn,tban->tba", coef, u[..., :-1])

    masked = (l + u[..., -1]).masked_fill(av < 0.5, -1e9)
    if return_skill_logits:
        return masked, h_next, contrib
    return masked, h_next


def take(vec, ids, a):
    for i in ids:
        vec.parents[i].send(("step", a[i].tolist()))
    return [vec.parents[i].recv() for i in ids]


def metrics(o, av, acts):
    E = o[:, 4:49].reshape(5, 5, 9)
    attack = acts[acts >= 6]
    return [
        int(v)
        for v in [
            (av[:, 0] == 0).sum(),
            (E[:, :, 4].max(1) > 0).sum(),
            (av[:, 6:].sum(1) > 0).sum(),
            len(attack),
            np.bincount(attack, minlength=11).max(),
            np.rint(10 * o[:, 85:87].sum()),
            np.rint(100 * o[av[:, 0] == 0, 87:89].std(0).sum()) if np.any(av[:, 0] == 0) else 0,
        ]
    ] + acts.tolist()


def _stratum_name(ep):
    return ("stalker" if ep["vanguard"] == "stalker" else "zealot") + ("_far" if ep["far"] else "_near")


def _new_prof():
    return dict(steps=0, flips=0, s_chosen=0.0, s_west=0.0, n_west=0, s_east=0.0, n_east=0, s_atk=0.0, n_atk=0)


@torch.no_grad()
def evaluate(vec, s, k, lib, tac, base, count, collect_profiles=False, model_override=None):
    if model_override is not None:
        net, w = model_override
    else:
        net, w = new(s, k, lib)
    net.eval()
    slices = skill_slices(lib)
    do_prof = bool(collect_profiles and slices)
    profs = {
        nm: {st_nm: _new_prof() for st_nm in ("stalker_near", "stalker_far", "zealot_near", "zealot_far")}
        for nm, _, _ in slices
    }
    out = []
    for j in range(0, count, N):
        live = list(range(N))
        o, st, av, meta = reset(vec, base + j)
        eps = [dict(**row, trace=[]) for row in meta]
        lead = o[:, :, 87] * 32 > 12
        hist = torch.zeros((1, N * 5, net.hidden_dim), device=device)
        last = torch.zeros((N * 5, 11), device=device)
        prev = -np.ones((N, 5), "f")
        for tick in range(vec.episode_limit):
            b, _, ev, geo = signals(lib, o, av, prev, np.full(N, tick), lead, tac)
            x = net.build_actor_input(tensor(o).reshape(-1, 92), last, None)
            u_t = tensor(b).flatten(0, 1)[None]
            av_t = tensor(av).flatten(0, 1)[None]
            g_t = tensor(geo).flatten(0, 1)[None]
            if do_prof:
                l, hist, contrib = actor(net, w, x[None], u_t, av_t, hist, geo=g_t, return_skill_logits=True)
                l_np = l[0].cpu().numpy().reshape(N, 5, 11)
                c_np = contrib[0].cpu().numpy().reshape(N, 5, 11, -1)
            else:
                l, hist = actor(net, w, x[None], u_t, av_t, hist, geo=g_t, return_skill_logits=False)
                l_np = c_np = None
            act = l[0].argmax(-1)
            last = F.one_hot(act, 11).float()
            prev = act.cpu().numpy().reshape(N, 5)

            if do_prof:
                for i in live:
                    sn = _stratum_name(eps[i])
                    for idx_s, (nm, f0, f1) in enumerate(slices):
                        gate_i = ev[idx_s][i, :, 0]
                        pf = profs[nm][sn]
                        sk_sum = c_np[i, :, :, f0:f1].sum(-1)  # [5, 11]
                        for ag in range(5):
                            if not gate_i[ag] or av[i, ag, 0] > 0.5:
                                continue
                            pf["steps"] += 1
                            a_ch = int(prev[i, ag])
                            pf["s_chosen"] += float(sk_sum[ag, a_ch])
                            no_sk_logits = l_np[i, ag] - sk_sum[ag]
                            if int(no_sk_logits.argmax()) != a_ch:
                                pf["flips"] += 1
                            if av[i, ag, 5] > 0.5:
                                pf["s_west"] += float(sk_sum[ag, 5])
                                pf["n_west"] += 1
                            if av[i, ag, 4] > 0.5:
                                pf["s_east"] += float(sk_sum[ag, 4])
                                pf["n_east"] += 1
                            atk_mask = av[i, ag, 6:] > 0.5
                            if atk_mask.any():
                                pf["s_atk"] += float(sk_sum[ag, 6:][atk_mask].mean())
                                pf["n_atk"] += 1

            results = take(vec, live, prev)
            for i, (oo, _, aa, rew, done, info) in zip(live.copy(), results):
                v = eps[i]["slot"]
                pos = o[i, :, 87:89] * 32
                alive = av[i, :, 0] == 0
                ok = alive & (np.arange(5) != v)
                dist = float(np.linalg.norm(pos - pos[v], axis=1)[ok].min()) if alive[v] and ok.any() else -1.0
                target = int(prev[i, v])
                same = target >= 6 and (prev[i] == target).sum() >= 2
                eps[i]["trace"].append(
                    metrics(o[i], av[i], prev[i])
                    + [
                        round(dist, 3),
                        int(same),
                        int(alive[v]),
                        int(round(100 * o[i, v, 85])),
                        int(round(100 * o[i, v, 86])),
                        int(round(100 * o[i, v, 87])),
                        int(round(100 * o[i, v, 88])),
                        int(info["dead_enemies"]),
                    ]
                )
                if done:
                    eps[i]["win"] = int(info.get("battle_won", False))
                    live.remove(i)
                else:
                    o[i], av[i] = oo, aa
            if not live:
                break
        assert not live
        out += eps
        print(s, k, "evaluated", len(out), time.time(), flush=True)

    if not collect_profiles:
        return out

    fmt = {}
    for nm, by_s in profs.items():
        fmt[nm] = {}
        for sn, pf in by_s.items():
            st_c = pf["steps"]
            if st_c == 0:
                fmt[nm][sn] = dict(steps=0, flips=0, chosen=0.0, west=0.0, east=0.0, atk=0.0)
            else:
                fmt[nm][sn] = dict(
                    steps=st_c,
                    flips=pf["flips"],
                    chosen=round(pf["s_chosen"] / st_c, 3),
                    west=round(pf["s_west"] / max(1, pf["n_west"]), 3),
                    east=round(pf["s_east"] / max(1, pf["n_east"]), 3),
                    atk=round(pf["s_atk"] / max(1, pf["n_atk"]), 3),
                )
    return out, fmt


@torch.no_grad()
def compute_skill_loo(vec, s, k, lib, tac, dev_eps):
    """Exact paired leave-one-out dev delta per skill (near vs far) on current checkpoint."""
    if not lib:
        return {}
    net, w = new(s, k, lib)
    net.eval()
    base_wins = np.array([e["win"] for e in dev_eps], int)
    is_far = np.array([bool(e["far"]) for e in dev_eps], bool)
    base_rev = [x for x in tac.get("revise_gate", [])]
    loo = {}
    for h in lib:
        nm = h["name"]
        rev_off = [x for x in base_rev if x["name"] != nm] + [dict(name=nm, gate="0")]
        tac_off = dict(route=tac.get("route", []), revise_gate=rev_off, priority=tac.get("priority", []))
        eps_off = evaluate(vec, s, k, lib, tac_off, DEVFIRST, DEV, collect_profiles=False, model_override=(net, w))
        off_wins = np.array([e["win"] for e in eps_off], int)
        diff = base_wins - off_wins
        loo[nm] = dict(
            delta_total=int(diff.sum()),
            delta_near=int(diff[~is_far].sum()),
            delta_far=int(diff[is_far].sum()),
            saved=int((diff == 1).sum()),
            lost=int((diff == -1).sum()),
        )
    return loo


def base_run(vec, s):
    p = path(s) / "base.json"
    if not p.exists():
        eps = evaluate(vec, s, "base", [], blank(), DEVFIRST, DEV, collect_profiles=False)
        save(p, dict(ck=sha(ck(s)), bank=[], tactics=blank(), dev=eps, skill_profiles={}, skill_loo={}))


if __name__ == "__main__":
    s = SEEDS[int(sys.argv[1])]
    vec = StrictVec(N, base_seed=s * 100)
    try:
        base_run(vec, s)
    finally:
        vec.close()
