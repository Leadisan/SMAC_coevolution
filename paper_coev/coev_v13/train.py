"""Role-masked multi-agent PPO. Frozen teammates act throughout each native game."""
import hashlib
import time
from collections import Counter

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from paper_coev.coev_v9.worker import CommonStart
from paper_coev.coev_v9.stage1 import DisjointPortLedgerEnv, _next_ledger_dir
from paper_coev.vec_env import SMACv2EpisodeFactory
from paper_coev.coev_options.options import extract_ally_xy_vit
from .common import require, sha, digest
from .policy import Option
from .contracts import matches, credit, selected
from .arena import Engine, load_actors
from .archive import TrainingArchive

STEPS = (183336, 183336, 183328)
PILOT = 32768


def phase_steps(rid, phase):
    """The common inherited round is already paid for. Each new round funds two pilots."""
    require(rid in (2, 3) and phase in ('pilot', 'finish'), 'invalid training segment')
    return PILOT if phase == 'pilot' else STEPS[rid-1] - 2*PILOT


def native_seed(seed, rid, phase):
    # Separate worker, factory and paired-reset streams fit inside each 40k window.
    return 130000000 + (seed-6100)*10000 + 80000*rid + (40000 if phase == 'finish' else 0)


def net_hash(state):
    signature = hashlib.sha256()
    for tensor in state.values():
        signature.update(tensor.detach().cpu().numpy().tobytes())
    return signature.hexdigest()


def initialize(seed, device, source=None):
    # Loading different numbers of frozen modules advances the CPU generator.
    torch.manual_seed(seed)
    actor = Option().to(device)
    if source is not None:
        require(sha(source['ckpt']) == source['sha'], 'pilot checkpoint drift')
        actor.load_state_dict(torch.load(source['ckpt'], map_location=device, weights_only=True))
    return actor, net_hash(actor.state_dict())


def successor(o, avail):
    """Same Protoss public layout and visibility convention as before the action."""
    xy, vit, alive = extract_ally_xy_vit(o, 'protoss')
    block = o[:, 4:4+9*len(o)].reshape(len(o), len(o), 9)
    vis = (block[:, :, 0] > 0) | (block[:, :, 1] > 0) | (block[:, :, 4] > 0)
    hp = .5 * (block[:, :, 4] + block[:, :, 5])
    dist = np.where(vis, block[:, :, 1], 2.)
    nearest = dist.min(1)
    shoot = (avail[:, 6:] > .5) & alive[:, None]
    return dict(xy=xy, vit=vit, alive=alive, nearest=nearest, visible=vis.any(0),
                enemy_hp=np.where(vis, hp, 0.).max(0), nearest_en_dist=nearest,
                dist=dist, vis=vis, shoot=shoot, can_attack=shoot.any(1))


def sample_spec(factory, task, i):
    for _ in range(64):
        spec = factory.next_spec()
        if matches(spec, task, i):
            return spec, False
    # The final rejected draw has a biased distribution. Use a fresh natural reset.
    return factory.next_spec(), True


def gae(val, rew, stop):
    adv = torch.zeros_like(rew)
    tail = 0.
    for t in reversed(range(len(rew))):
        cont = .995 * (1. - stop[t])
        tail = rew[t] - val[t] + cont * (val[t+1] + .975 * tail)
        adv[t] = tail
    return adv


def actor_advantage(adv, shaping, local, mask, progress):
    """Replace immediate group shaping with individual credit on the active agents.

    The critic's return still contains group credit through later interactions.
    Removing just the current term preserves immediate native reward, future GAE
    terms and the state baseline. A singleton still gets its own signed credit.
    """
    delayed = (adv - shaping).unsqueeze(-1).expand_as(mask)[mask]
    own = local[mask]

    def norm(v):
        return (v - v.mean()) / v.std(unbiased=False).clamp_min(.045)
    return norm(norm(delayed) + (.2 + .85*(1-progress)**2) * norm(own))


def update(actor, value, opts, frames, states, rewards, done, local, progress, device, *, shaping):
    aopt, vopt = opts
    aopt.param_groups[0]['lr'] = .00012 + .00058*(1-progress)
    vopt.param_groups[0]['lr'] = .00020 + .00055*(1-progress)
    states = torch.as_tensor(np.stack(states), device=device, dtype=torch.float32)
    rew = torch.as_tensor(rewards, dtype=torch.float32)
    with torch.no_grad():
        val = value(states).squeeze(-1).cpu()
        adv = gae(val, rew, torch.as_tensor(done, dtype=torch.float32))
        target = (val[:-1] + adv).to(device).flatten()
    states = states[:-1].flatten(0, 1)
    for _ in range(4):
        for idx in torch.randperm(len(target), device=device).chunk(2):
            vloss = F.smooth_l1_loss(value(states[idx]).squeeze(-1), target[idx])
            vopt.zero_grad(set_to_none=True)
            vloss.backward()
            nn.utils.clip_grad_norm_(value.parameters(), 5., error_if_nonfinite=True)
            vopt.step()
    x, p, mask, action, old = [torch.stack(buf) for buf in zip(*frames)]
    active = int(mask.sum().item())
    if active < 4:
        return dict(active=active, updates=0)
    delta = actor_advantage(adv.to(device), torch.as_tensor(shaping, device=device),
                            torch.as_tensor(local, device=device), mask, progress)
    x, p, action, old = [v[mask] for v in (x, p, action, old)]
    lp0 = p.log_softmax(-1)
    updates = 0
    approx = []
    for _ in range(5):
        perm = torch.randperm(active, device=device)
        for idx in perm.split(min(1024, max(96, (active+1)//2))):
            dist = torch.distributions.Categorical(logits=actor(x[idx], p[idx]))
            lp = dist.log_prob(action[idx])
            drift = lp - old[idx]
            ratio = drift.clamp(-9, 9).exp()
            pg = -torch.minimum(ratio*delta[idx], ratio.clamp(.83, 1.17)*delta[idx]).mean()
            kl = (dist.probs * (dist.logits - lp0[idx])).sum(-1).mean()
            loss = pg - (.006 + .018*(1-progress))*dist.entropy().mean() + .012*kl
            aopt.zero_grad(set_to_none=True)
            loss.backward()
            nn.utils.clip_grad_norm_(actor.parameters(), 1., error_if_nonfinite=True)
            aopt.step()
            updates += 1
            approx.append(float(.5 * drift.square().mean().detach()))
        if approx[-1] > .035:
            break
    return dict(active=active, updates=updates, kl=float(np.mean(approx)), critic=float(vloss.detach()))


def train(root, job, port, device, preflight_steps=None):
    started = time.monotonic()
    rid = job['round']
    key = job['learner']
    phase = job.get('phase', 'pilot')
    native = native_seed(job['seed'], rid, phase)
    if preflight_steps is None:
        steps = phase_steps(rid, phase)
        require(key == str(rid) and steps == job['steps'], 'training segment mismatch')
    else:
        steps = preflight_steps
    require(phase in ('pilot', 'finish') and ('ckpt' in job['lib'][key]) == (phase == 'finish'),
            'invalid warm start')
    source = job['lib'][key] if phase == 'finish' else None
    # Continue the selected actor's annealing schedule, restarting only optimizer,
    # critic and environment streams. The unselected pilot contributes no updates.
    previous_steps = source['steps'] if source else 0
    horizon = steps + previous_steps if preflight_steps else STEPS[rid-1] - PILOT
    count = 8
    require(steps > 0 and steps % count == 0 and key in selected(job['plan']), 'training plan')
    torch.manual_seed(native + 31)
    np.random.seed(native + 31)
    teammates = {k:q for k,q in job['lib'].items() if k != key}
    base, others = load_actors(job['base'], teammates, device)
    require(set(others) == set(teammates), 'missing frozen teammate')
    actor, init_sha = initialize(native + 31, device, source)
    engine = Engine(job['plan'], job['lib'], base, {**others, key: actor}, count, device, training=key)
    task = job['lib'][key]['task']
    journal = _next_ledger_dir(root, 'train')
    v = DisjointPortLedgerEnv(count, journal, native, port_slot_offset=port)
    archive = None
    log = []
    try:
        archive = TrainingArchive(journal / 'public.episodes', count)
        v.parents = [CommonStart(p, native+20000+i) for i,p in enumerate(v.parents)]
        value = nn.Sequential(nn.LayerNorm(v.state_shape), nn.Linear(v.state_shape, 256), nn.SiLU(),
                              nn.Linear(256, 128), nn.SiLU(), nn.Linear(128, 1)).to(device)
        opts = (torch.optim.Adam(actor.parameters(), eps=1e-5),
                torch.optim.Adam(value.parameters(), eps=1e-5))
        frozen = [(p, p.detach().clone()) for m in [base, *others.values()] for p in m.parameters()]
        require({id(a) for a in actor.parameters()}.isdisjoint(id(a) for a, _ in frozen)
                and not any(p.requires_grad for p, _ in frozen), 'old policies trainable')
        factories = [SMACv2EpisodeFactory('protoss', 'in_dist', 5, native+31+1307*(i+1)) for i in range(count)]
        obs = np.zeros((count, 5, v.obs_shape), np.float32)
        state = np.zeros((count, v.state_shape), np.float32)
        av = np.zeros((count, 5, 11), np.float32)
        stats = Counter(steps=0, active=0, agents=0, updates=0, frames=0, parallel=0,
                        fallback_resets=0, resets=0, episodes=0, wins=0, active_episodes=0)
        seen = [set() for _ in range(count)]

        def reset(which):
            for i in which:
                # CommonStart replaces the very first draw for paired native reward scaling.
                spec, fallback = sample_spec(factories[i], task, i)
                stats['fallback_resets'] += int(fallback and bool(v.parents[i].identities))
                stats['resets'] += 1
                seen[i].clear()
                v.parents[i].send(('reset', spec))
            for i in which:
                obs[i], state[i], av[i], _ = v.parents[i].recv()
                engine.reset_env(i, obs[i], av[i])

        reset(range(count))
        snapshots = {}
        native_sum = dense_sum = abs_dense = 0.

        def snapshot(label):
            require(all(torch.isfinite(p).all() for p in actor.parameters()), 'nonfinite option')
            file = root / (label+'.pt')
            torch.save(actor.state_dict(), file)
            snapshots[label] = dict(ckpt=str(file), sha=sha(file), steps=stats['steps'])

        while stats['steps'] < steps:
            tmax = min(128, (steps-stats['steps'])//count)
            progress = (previous_steps + stats['steps'])/horizon
            frames = []
            states = [state.copy()]
            rewards, done, shaping = np.zeros((3, tmax, count), np.float32)
            local = np.zeros((tmax, count, 5), np.float32)
            for t in range(tmax):
                acts = engine.act(obs, av, range(count), False)
                require((np.take_along_axis(av, acts[..., None], -1) > .5).all(), 'illegal action')
                frames.append(engine.batch)
                with v.column('skill_train'):
                    for p, a in zip(v.parents, acts, strict=True):
                        p.send(('step', a.tolist()))
                    records = [p.recv() for p in v.parents]
                reset_ids = []
                for w, (o, st, avail, r, term, info) in enumerate(records):
                    s, groups, a = engine.previous[w]
                    for old, members in groups.items():
                        if old != key:
                            stats['retained_'+old] += int(members.sum())
                    if key in groups:
                        m = groups[key]
                        require(s['alive'][m].all(), 'dead unit credited')
                        local[t,w] = credit(s, successor(o, avail), m, a, key, task)
                        bonus = float(local[t,w,m].mean())
                        shaping[t,w] = .34 * (1. - .75*progress) * bonus
                        agents = int(m.sum())
                        stats['frames'] += 1
                        stats['agents'] += agents
                        stats['parallel'] += int(len(groups) > 1)
                        stats['active_episodes'] += int(key not in seen[w])
                        for old in others:
                            stats['after_'+old] += int(old in seen[w])
                            stats['parallel_'+old] += int(old in groups)
                        stats[engine.route[w].cell] += agents
                        stats[engine.route[w].roster] += agents
                    seen[w].update(groups)
                    win = bool(info.get('battle_won', False))
                    team = .3*float(r) - float(term and not win)
                    rewards[t,w] = team + shaping[t,w]
                    native_sum += team
                    dense_sum += float(shaping[t,w])
                    abs_dense += abs(float(shaping[t,w]))
                    done[t,w] = float(term)
                    archive.transition(w, engine.info[w].frames[-1], obs[w], r, shaping[t,w], local[t,w])
                    if term or stats['steps'] + count == steps:
                        engine.on_terminal(w, o, avail)
                        archive.finish(w, engine.get_env_telemetry(w), o, win if term else None)
                    if term:
                        stats['episodes'] += 1
                        stats['wins'] += int(win)
                        reset_ids.append(w)
                    else:
                        obs[w], state[w], av[w] = o, st, avail
                if reset_ids:
                    reset(reset_ids)
                states.append(state.copy())
                stats['steps'] += count
            up = update(actor, value, opts, frames, states, rewards, done, local, progress, device, shaping=shaping)
            stats['active'] += up['active']
            stats['updates'] += up['updates']
            if 'early' not in snapshots and stats['steps'] >= steps//2:
                snapshot('early')
            if stats['steps'] % 16384 == 0 or stats['steps'] == steps:
                log.append(dict(steps=stats['steps'], active=stats['active'],
                                fps=round(stats['steps']/(time.monotonic()-started), 1), last=up))
                print(job['tag'], log[-1], flush=True)
        require(stats['active'] == stats['agents'], 'role credit count mismatch')
        require(all(torch.equal(p, x) for p,x in frozen), 'old actor drift')
        final_sha = net_hash(actor.state_dict())
        unchanged = init_sha == final_sha
        inactive = not stats['updates'] or unchanged
        require(stats['updates'] or unchanged, 'untrained actor changed')
        if inactive:
            print('WARNING inactive learner', job['tag'], stats['active'], stats['updates'], flush=True)
        stats['inactive'] = int(inactive)
        snapshot('late')
        index = archive.seal(stats)
        rec = dict(job_sha=digest(job), stats=dict(stats), journal=str(journal), steps=v.counts(), archive=index,
                   history=log, snapshots=snapshots, native_seed=native, inactive=inactive,
                   resets=[c.identities for c in v.parents], first=[c.first_state for c in v.parents],
                   phase=phase, initial_net=init_sha, final_net=final_sha,
                   warm_sha=source['sha'] if source else None, prior_steps=previous_steps,
                   old_unchanged=True, native_scaled=native_sum,
                   shaping=dense_sum, abs_shaping=abs_dense, skip_norm=actor.skip.weight.norm().item(),
                   net_norm=actor.net[-1].weight.norm().item(), seconds=round(time.monotonic()-started, 1))
        require(stats['steps'] == steps == rec['steps']['skill_train'] == sum(rec['steps'].values()), 'steps')
        require(stats['resets'] == stats['episodes']+count == sum(map(len,rec['resets'])), 'reset mismatch')
        return rec
    finally:
        if archive is not None:
            archive.close()
        v.close()
