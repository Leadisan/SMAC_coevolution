"""Episode-disjoint validation and legal-action recurrent behavior cloning."""
import copy
import torch
import torch.nn.functional as F


def masked_logits(logits, avail, temperature=1.5):
    if temperature <= 0 or not torch.isfinite(torch.tensor(temperature)):
        raise ValueError('Temperature must be finite and positive')
    if not (avail > .5).any(-1).all():
        raise ValueError('Empty legal action set')
    return (logits / temperature).masked_fill(avail < .5, -1e9)


def distill(model, data, n_agents, epochs=25, lr=1e-3, temperature=1.5, patience=5, seed=101):
    # Keep every agent and timestep from one episode in the same partition.
    n_eps = data['obs'].shape[1] // n_agents
    if n_eps < 2:
        raise ValueError('BC requires at least two independent episodes')
    g = torch.Generator().manual_seed(seed)
    order = torch.randperm(n_eps, generator=g).tolist()
    cut = max(1, min(n_eps - 1, int(.8 * n_eps)))
    device = data['obs'].device
    def indices(eps):
        return torch.tensor([e*n_agents+a for e in eps for a in range(n_agents)], device=device)
    tr, va = indices(order[:cut]), indices(order[cut:])
    opt = torch.optim.Adam(model.parameters(), lr=lr, weight_decay=1e-4)
    for _ in range(10):
        model.value_norm.update(data['ret'][:, tr][data['active'][:, tr] > .5])
    def losses(idx):
        d = {k: v[:, idx] for k,v in data.items()}
        h = torch.zeros(1,len(idx),model.hidden_dim,device=device)
        z,_ = model._encode_actor(model.build_actor_input(d['obs'],d['la'],d['aid']),h)
        z = masked_logits(z,d['avail'],temperature)
        valid = d['avail'].gather(-1,d['act'].unsqueeze(-1)).squeeze(-1) > .5
        if not (valid | (d['active'] < .5)).all():
            raise ValueError('Teacher selected illegal action')
        ce = F.cross_entropy(z.flatten(0,1),d['act'].flatten(),reduction='none').reshape_as(d['active'])
        denom = d['active'].sum().clamp_min(1)
        ce = (ce*d['active']).sum()/denom
        v,_ = model._encode_critic(model.build_critic_input(d['state'],d['obs'],d['aid']),h)
        vl = (F.smooth_l1_loss(v,model.value_norm.normalize(d['ret']),reduction='none')*d['active']).sum()/denom
        return ce,vl,z,d
    best, bad, best_state, history = float('inf'),0,None,[]
    for epoch in range(epochs):
        model.train()
        for idx in tr.split(250):
            ce,vl,_,_ = losses(idx)
            opt.zero_grad();(ce+.5*vl).backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(),10);opt.step()
        model.eval()
        with torch.no_grad():val,_,_,_ = losses(va)
        score=float(val);history.append(score)
        if score < best-1e-6:
            best, bad, best_state = score,0,copy.deepcopy(model.state_dict())
        else:
            bad+=1
            if bad>=patience:break
    if best_state is None:raise ValueError('No finite validation result')
    model.load_state_dict(best_state)
    # Calibrate only on held-out demo episodes; never look at evaluation panels.
    with torch.no_grad():
        val_ce, val_vl, z_val, d = losses(va)
        _, _, z_tr, d_tr = losses(tr)
        tr_pred = z_tr.argmax(dim=-1)
        tr_act_m = d_tr['active'] > .5
        tr_acc = float((tr_pred[tr_act_m] == d_tr['act'][tr_act_m]).float().mean().item()) if tr_act_m.any() else 0.0
        va_pred = z_val.argmax(dim=-1)
        va_act_m = d['active'] > .5
        va_acc = float((va_pred[va_act_m] == d['act'][va_act_m]).float().mean().item()) if va_act_m.any() else 0.0

        h = torch.zeros(1, len(va), model.hidden_dim, device=device)
        z, _ = model._encode_actor(model.build_actor_input(d['obs'], d['la'], d['aid']), h)
        legal = d['avail'] > .5
        active = (d['active'] > .5) & (legal.sum(-1) > 1)
        def entropy(scale):
            dist = torch.distributions.Categorical(logits=masked_logits(z * scale, d['avail'], 1.))
            ent = dist.entropy() / legal.sum(-1).float().clamp_min(2).log()
            return float(ent[active].mean()) if active.any() else 0.
        if not active.any():
            raise ValueError('No nontrivial validation actions for entropy check')
        lo, hi = 1e-4, 1e4
        for _ in range(50):
            mid = (lo + hi) / 2
            if entropy(mid) > .5:
                lo = mid
            else:
                hi = mid
        scale = (lo + hi) / 2
        ent = entropy(scale)
        if not .35 <= ent <= .65:
            raise ValueError(f'Validation entropy {ent:.4f} outside acceptance range [0.35, 0.65]')
        model.actor_logit_scale.mul_(scale)
        dist_final = torch.distributions.Categorical(logits=masked_logits(z * scale, d['avail'], 1.))
        raw_ent = float(dist_final.entropy()[active].mean().item())
    return dict(
        validation_ce=float(val_ce),
        validation_v_loss=float(val_vl),
        validation_action_acc=va_acc,
        train_action_acc=tr_acc,
        validation_history=history,
        epochs_run=len(history),
        train_episode_ids=order[:cut],
        validation_episode_ids=order[cut:],
        bc_temperature=temperature,
        calibrated_logit_scale=float(model.actor_logit_scale.item()),
        weight_decay=1e-4,
        validation_raw_entropy=raw_ent,
        validation_normalized_entropy=ent,
        entropy_scope='held-out demonstration episodes; no guarantee on unseen distributions',
    )
