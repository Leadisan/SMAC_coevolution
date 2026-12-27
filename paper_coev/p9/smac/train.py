"""Recurrent PPO with contextual skill weights (CTX_DIM=22), signed profiles, and per-skill LOO dev audit."""
from diagnose import *


def train(vec, s, a, r):
    k = key(a, r)
    parent = key(a, r - 1)
    d = path(s)
    p = d / (k + ".json")
    if p.exists():
        return
    assert not (Z / "sealed.json").exists()
    row = read(d / (parent + ".json"))
    lib,tac=ct.policy(d,a,r,row)
    validate(lib,tac)
    pre=[]
    if lib:
        with np.load(d/'states.npz') as obs:
            _,_,ev,_=signals(lib,obs['o'],obs['av'],obs['prev'],obs['t'],obs['lead'],tac)
            pre=np.stack(ev).sum((1,2)).tolist()
    bank_states=[]
    rng = s * 100 + r
    torch.manual_seed(rng)
    model, w = new(s, parent, lib)
    model.train()
    initial = w.detach().clone()
    actors = model.actor_parameters()
    critics = model.critic_parameters()
    init_p = [x.detach().clone() for x in actors]
    opt = torch.optim.Adam(
        [
            dict(params=actors, lr=2.0e-5),
            dict(params=critics, lr=1e-4),
            dict(params=[w], lr=0.012, weight_decay=1e-3),
        ],
        eps=1e-5,
    )
    cases = []
    live = []
    ha = torch.zeros((1, N * 5, model.hidden_dim), device=device)
    hc = ha.clone()
    ident = torch.eye(5, device=device).repeat(N, 1)
    mask = torch.zeros((N * 5, 1), device=device)
    ledger = []
    usage = np.zeros((len(lib), 2), int)

    def cin():
        return model.build_critic_input(tensor(st).repeat_interleave(5, 0), tensor(o).flatten(0, 1), ident)

    for batchid in range(BATCHES):
        ha0, hc0 = ha, hc
        batch = []
        wins = []
        native = []
        extra = []
        active_steps = 0
        cue = 0
        with torch.no_grad():
            while active_steps < N * H:
                if not live:
                    o, st, av, meta = reset(vec, trainseed(s, r) + len(cases))
                    cases.extend(meta)
                    lead = o[:, :, 87] * 32 > 12
                    t = np.zeros(N, int)
                    live = list(range(N))
                    prev = -np.ones((N, 5), "f")
                    last = torch.zeros((N * 5, 11), device=device)
                    assert not mask.any()
                ids = live[: N * H - active_steps]
                stepped = np.zeros(N, bool)
                stepped[ids] = True
                real = tensor(stepped).repeat_interleave(5).bool()
                b, bonus, ev, geo = signals(lib, o, av, prev, t, lead, tac)
                if k=='ppo1' and batchid==0:
                    bank_states.append({nm:arr[ids].copy() for nm,arr in dict(o=o,av=av,prev=prev,t=t,lead=lead).items()})
                if lib:
                    usage += np.stack(ev)[:, ids].sum((1, 2))
                span = np.where(av > 0, b[..., -1], -5).max(2) - np.where(av > 0, b[..., -1], 5).min(2)
                cue += int((span[ids] > 1e-5).sum())
                x = model.build_actor_input(tensor(o).flatten(0, 1), last, None)
                c = cin()
                u = tensor(b).flatten(0, 1)
                g_t = tensor(geo).flatten(0, 1)
                av_t = tensor(av).flatten(0, 1)
                l, h1 = actor(model, w, x[None], u[None], av_t[None], ha, mask[None], geo=g_t[None])
                v, h2 = model._encode_critic(c[None], hc, mask[None])
                ha = torch.where(real[None, :, None], h1, ha)
                hc = torch.where(real[None, :, None], h2, hc)
                dist = torch.distributions.Categorical(logits=l[0])
                ac = dist.sample()
                logp = dist.log_prob(ac)
                act = ac.cpu().numpy().reshape(N, 5)
                assert np.take_along_axis(av, act[..., None], axis=-1)[ids].all()
                results = take(vec, ids, act)
                done = np.zeros(N, bool)
                team = np.zeros(N, "f")
                for i, (oo, ss, aa, reward, end, info) in zip(ids, results):
                    assert "dead_allies" in info and "dead_enemies" in info
                    done[i] = end
                    team[i] = reward
                    if not end:
                        o[i], st[i], av[i] = oo, ss, aa
                    else:
                        wins.append(int(info["battle_won"]))
                        live.remove(i)
                aux = 0.08 * np.take_along_axis(bonus, act[..., None], axis=2)[..., 0]
                native.extend(team[ids].tolist())
                extra.extend(np.abs(aux[ids]).mean(1).tolist())
                rew = tensor(team[:, None] + aux).flatten()
                nxt = tensor(stepped & ~done).repeat_interleave(5)
                batch.append((x, c, u, g_t, av_t, ac, logp, model.value_norm.denormalize(v[0]), rew, mask, nxt, real))
                mask = torch.where(real[:, None], nxt[:, None], mask)
                t[ids] += 1
                last = torch.where(real[:, None], F.one_hot(ac, 11).float(), last)
                prev[ids] = act[ids]
                active_steps += len(ids)

            xx, cc, uu, gg, avail, actions, lp, values, rewards, masks, post, valid = [torch.stack(v) for v in zip(*batch)]
            vs, _ = model._encode_critic(cin()[None], hc, mask[None])
            vn = model.value_norm.denormalize(vs[0])
            gae = torch.zeros_like(vn)
            ad = torch.zeros_like(values)
            for j in reversed(range(len(batch))):
                delta = rewards[j] + 0.99 * post[j] * vn - values[j]
                gae = torch.where(valid[j], delta + 0.99 * 0.95 * post[j] * gae, gae)
                ad[j] = gae
                vn = torch.where(valid[j], values[j], vn)
            alive = (avail[:, :, 0] < 0.5) & valid
            assert int(valid.sum()) == N * H * 5 and active_steps == len(native) == N * H
            target = ad + values
            model.value_norm.update(target[alive])
            norm = model.value_norm.normalize(target)
            adv = ((ad - ad[alive].mean()) / (ad[alive].std() + 1e-6))[alive]

        losses = []
        for epoch in range(4):
            logits, _ = actor(model, w, xx, uu, avail, ha0, masks, geo=gg)
            d2 = torch.distributions.Categorical(logits=logits)
            dif = (d2.log_prob(actions) - lp)[alive]
            mismatch = dif.abs().max().item()
            if epoch == 0:
                assert mismatch < 0.002, (s, k, batchid, mismatch)
            ratio = dif.exp()
            policy = -torch.minimum(ratio * adv, ratio.clamp(0.85, 1.15) * adv).mean() - 0.002 * d2.entropy()[alive].mean()
            pred, _ = model._encode_critic(cc, hc0, masks)
            value = 0.5 * (pred[alive] - norm[alive]).square().mean()
            opt.zero_grad()
            (policy + value).backward()
            for group in (actors, critics, [w]):
                torch.nn.utils.clip_grad_norm_(group, 1.0, error_if_nonfinite=True)
            opt.step()
            losses.append([policy.item(), value.item(), mismatch])
        ledger.append(
            dict(
                batch=batchid,
                updates=losses,
                steps=len(native),
                idle=len(batch) * N - len(native),
                cue=cue,
                games=len(wins),
                wins=sum(wins),
                mean_reward=float(np.mean(native)),
                mean_abs_bonus=float(np.mean(extra)),
            )
        )
        print(s, k, batchid + 1, len(wins), sum(wins), time.time(), flush=True)

    f = d / (k + ".pt")
    torch.save(dict(net=model.state_dict(), w=w.detach()), f)
    delta = float(torch.stack([(v.detach() - v0).square().sum() for v, v0 in zip(actors, init_p)]).sum().sqrt().item())
    assert delta > 0

    if bank_states:
        np.savez_compressed(d/'states.npz',**{nm:np.concatenate([w[nm]for w in bank_states]) for nm in bank_states[0]})
    episodes=[];alt=[];profiles={};hits=[];probe={}
    if r<3:
        episodes,profiles,hits=measure(vec,s,k,lib,tac,True)
        nm=ct.target(lib,profiles)
        alt=measure(vec,s,k,lib,ct.switch(lib,tac,{nm}),False,nm is None)
        probe={'disabled':nm,'mode':'remove' if nm else 'sample'}
        for far in [False,True]:
            pairs=[]
            for x,y in zip(episodes,alt):
                assert x['initial_state_hash']==y['initial_state_hash'] and x['seed']==y['seed']
                if x['far']==far and 'win'in x and 'win'in y:pairs.append(x['win']-y['win'])
            probe['far' if far else 'near']=dict(n=len(pairs),saved=pairs.count(1),lost=pairs.count(-1))
    save(p,dict(ck=sha(f),parent=parent,parent_model=row['ck'],rng=rng,bank=lib,tactics=tac,
             usage=usage.tolist(),actor_change=delta,weights=w.detach().norm(dim=0).cpu().numpy().round(5).tolist(),
             weight_update=(w.detach()-initial).norm(dim=0).cpu().tolist(),ledger=ledger,training_resets=cases,
             dev=episodes,probe_dev=alt,skill_profiles=profiles,probe=probe,hits=hits,preflight=pre))
    print('done',s,k,len(lib),len(episodes),time.time(),flush=True)

def lane(i):
    assert device.type=='cuda'
    assigned=SEEDS[i::9]
    vec=StrictVec(N,base_seed=assigned[0]*100)
    try:
        todo=[(s,a,r,k)for a,r,k in ct.tasks()for s in assigned]
        start=time.time()
        while todo:
            if time.time()-start>28800:raise TimeoutError(todo)
            ready=[]
            for s,a,r,k in todo.copy():
                d=path(s)
                if (d/(k+'.json')).exists():
                    todo.remove((s,a,r,k));continue
                if k!='ppo1' and not(d/'ppo1.json').exists():continue
                if not (d/(key(a,r-1)+'.json')).exists():continue
                if ct.needs(a,r) and not (d/'plans'/(node(a,r)+'.json')).exists():continue
                ready.append((s,a,r,k))
            if not ready:time.sleep(2);continue
            s,a,r,k=min(ready,key=lambda v:(v[2],['11','10','01','open','00','ppo'].index(v[1])))
            train(vec,s,a,r)
    finally:vec.close()
    print('complete',i,time.time(),flush=True)
if __name__=='__main__':lane(int(sys.argv[1]))
