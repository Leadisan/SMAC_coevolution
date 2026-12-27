from play import *
from play import _new_prof,_stratum_name
import contract as ct
@torch.no_grad()
def measure(vec, s, k, lib, tac, collect_profiles=False, stochastic=False):
    budget=2048;used=0;base=DEVFIRST;count=budget;model_override=None
    hits=[0]*len(lib)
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
        if used>=budget:break
        live = list(range(N))
        o, st, av, meta = reset(vec, base + j)
        eps = [dict(**row, trace=[]) for row in meta]
        lead = o[:, :, 87] * 32 > 12
        hist = torch.zeros((1, N * 5, net.hidden_dim), device=device)
        last = torch.zeros((N * 5, 11), device=device)
        prev = -np.ones((N, 5), "f")
        for tick in range(vec.episode_limit):
            ids=live[:budget-used]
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
            act = torch.distributions.Categorical(logits=l[0]).sample() if stochastic else l[0].argmax(-1)
            last = F.one_hot(act, 11).float()
            past=prev
            prev = act.cpu().numpy().reshape(N, 5)

            if do_prof:
                d,u=compute(o,av,past,np.full(N,tick))
                d['lead']=lead[:,:,None].astype('f')
                for idx_s,h in enumerate(lib):
                    m=np.broadcast_to(expr(h['success'],{**d,**u})>0,(N,5,11))
                    success=np.take_along_axis(m,prev[...,None],axis=2)[...,0]
                    hits[idx_s]+=int((success[ids]&ev[idx_s][ids,:,0]).sum())
                for i in ids:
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

            results = take(vec, ids, prev)
            used+=len(ids)
            for i, (oo, _, aa, rew, done, info) in zip(ids, results):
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
            if not live or used==budget:break
        assert not live or used==budget
        out += [e for e in eps if e["trace"]]

    assert sum(len(e["trace"]) for e in out)==budget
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
    return out, fmt,hits


