"""Stage-0 Part B: Real `gemini-4-neon-high` Round-1 Gate Verification on Disjoint Calibration Set (`24M`).

Runs across the 3 base seeds (`8100, 8200, 8300`) in parallel on 3 GPUs:
  1. Evaluates `base` on 32 disjoint calibration games (`24000000..24000031`).
  2. Calls `gemini-4-neon-high` (`agy`) to propose Round-1 `init1` skills `D1`.
  3. Trains 1 round of PPO (`BATCHES` x 512 joint steps) on disjoint training layouts (`24100000+`).
  4. Re-evaluates `init1` on the exact same 32 calibration games and reports:
     - Base vs R1 `win_pct`
     - Base vs R1 `w2_reach_4p_pct` & `w2_reach_5p_pct`
     - R1 `loss_given_w2_4p_pct` (headroom remaining for Round-2 `D2 + T2`!)
     - Exact `agy` token consumption per call.
"""
from __future__ import annotations

from pathlib import Path
import concurrent.futures
import json
import os
import sys
import time
import numpy as np
import torch
import torch.nn.functional as F

ROOT = Path("/home/ubuntu/yunpan/RSI-STAR")
P12 = ROOT / "paper_coev/smac_p12"
for p in (str(P12), str(ROOT)):
    if p not in sys.path:
        sys.path.insert(0, p)

import core
import features
import play
import coach
from paper_coev.coev_v5.llm_driver import request

STAGE0_ROOT = ROOT / "paper_coev/runs/smac_p12_stage0/r1_gate"
CAL_DEV = 24000000
CAL_TRAIN = 24100000


def run_one_seed(idx_pos: int):
    play.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    s = core.SEEDS[idx_pos]  # 32101, 32102, 32103 -> 8100, 8200, 8300
    d = STAGE0_ROOT / str(s)
    d.mkdir(parents=True, exist_ok=True)

    vec = play.StrictVec(core.N, base_seed=96000 + idx_pos * 100)
    try:
        # 1. Base eval on calibration set
        base_p = d / "base.json"
        if not base_p.exists():
            eps0 = play.evaluate(vec, s, "base", [], features.blank(), CAL_DEV, core.DEV, collect_profiles=False)
            core.save(base_p, dict(ck=core.sha(core.ck(s)), bank=[], tactics=features.blank(), dev=eps0))
        row0 = core.read(base_p)

        # 2. Gemini 4N High Round-1 (`init1`) call
        plan_p = d / "init1_plan.json"
        if not plan_p.exists():
            data = dict(
                round_to_design=1,
                wave2_deadline=core.WAVE2_DEADLINE,
                library=[],
                standing_tactics=features.blank(),
                latest_measured_round=0,
                feedback=[coach.packet(row0, True)],
            )
            body = coach.prompt(data)
            sch = coach.schema_for(1)
            for t in range(4):
                f = d / "calls" / f"try_{t:02d}"
                q = request(body, sch, f, coach.PROVIDER, coach.MODEL, timeout=600)
                m = core.read(f / "result.json")
                ans, bad = coach.accept(data, q)
                if ans["invent"]:
                    core.save(plan_p, dict(plan=ans, dropped=bad, usage=m.get("usage", {}), model=m.get("model_reported")))
                    break
        plan_rec = core.read(plan_p)
        lib = features.extend([], plan_rec["plan"])
        tac = features.blank()

        # 3. 1 Round of PPO training on disjoint CAL_TRAIN layouts
        r1_p = d / "init1.json"
        if not r1_p.exists():
            torch.manual_seed(s * 100 + 1)
            model, w = play.new(s, "base", lib, dev=play.device)
            model.train()
            actors = model.actor_parameters()
            critics = model.critic_parameters()
            opt = torch.optim.Adam(
                [
                    dict(params=actors, lr=2.5e-5),
                    dict(params=critics, lr=1e-4),
                    dict(params=[w], lr=0.015, weight_decay=1e-3),
                ],
                eps=1e-5,
            )
            live = []
            cases = 0
            ha = torch.zeros((1, core.N * 5, model.hidden_dim), device=play.device)
            hc = ha.clone()
            ident = torch.eye(5, device=play.device).repeat(core.N, 1)
            mask = torch.zeros((core.N * 5, 1), device=play.device)
            for batchid in range(core.BATCHES):
                ha0, hc0 = ha, hc
                batch = []
                active_steps = 0
                with torch.no_grad():
                    while active_steps < core.N * core.H:
                        if not live:
                            o, st, av, _m = core.reset(vec, CAL_TRAIN + idx_pos * 10000 + cases)
                            cases += core.N
                            lead = core.lead_mask(o)
                            t = np.zeros(core.N, int)
                            live = list(range(core.N))
                            prev = -np.ones((core.N, 5), "f")
                            last = torch.zeros((core.N * 5, 11), device=play.device)
                        ids = live[: core.N * core.H - active_steps]
                        stepped = np.zeros(core.N, bool)
                        stepped[ids] = True
                        real = play.tensor(stepped).repeat_interleave(5).bool()
                        b, bonus, _ev, geo = features.signals(lib, o, av, prev, t, lead, tac)
                        x = model.build_actor_input(play.tensor(o).flatten(0, 1), last, None)
                        c = model.build_critic_input(play.tensor(st).repeat_interleave(5, 0), play.tensor(o).flatten(0, 1), ident)
                        u = play.tensor(b).flatten(0, 1)
                        g_t = play.tensor(geo).flatten(0, 1)
                        av_t = play.tensor(av).flatten(0, 1)
                        l, h1 = play.actor(model, w, x[None], u[None], av_t[None], ha, mask[None], geo=g_t[None])
                        v, h2 = model._encode_critic(c[None], hc, mask[None])
                        ha = torch.where(real[None, :, None], h1, ha)
                        hc = torch.where(real[None, :, None], h2, hc)
                        dist = torch.distributions.Categorical(logits=l[0])
                        ac = dist.sample()
                        logp = dist.log_prob(ac)
                        act = ac.cpu().numpy().reshape(core.N, 5)
                        results = play.take(vec, ids, act)
                        done = np.zeros(core.N, bool)
                        team = np.zeros(core.N, "f")
                        for i, (oo, ss, aa, reward, end, info) in zip(ids, results):
                            done[i] = end
                            team[i] = reward
                            if not end:
                                o[i], st[i], av[i] = oo, ss, aa
                            else:
                                live.remove(i)
                        aux = 0.08 * np.take_along_axis(bonus, act[..., None], axis=2)[..., 0]
                        rew = play.tensor(team[:, None] + aux).flatten()
                        nxt = play.tensor(stepped & ~done).repeat_interleave(5)
                        batch.append((x, c, u, g_t, av_t, ac, logp, model.value_norm.denormalize(v[0]), rew, mask, nxt, real))
                        mask = torch.where(real[:, None], nxt[:, None], mask)
                        t[ids] += 1
                        last = torch.where(real[:, None], F.one_hot(ac, 11).float(), last)
                        prev[ids] = act[ids]
                        active_steps += len(ids)

                    xx, cc, uu, gg, avail, actions, lp, values, rewards, masks, post, valid = [torch.stack(v) for v in zip(*batch)]
                    c_end = model.build_critic_input(play.tensor(st).repeat_interleave(5, 0), play.tensor(o).flatten(0, 1), ident)
                    vs, _ = model._encode_critic(c_end[None], hc, mask[None])
                    vn = model.value_norm.denormalize(vs[0])
                    gae = torch.zeros_like(vn)
                    ad = torch.zeros_like(values)
                    for j in reversed(range(len(batch))):
                        delta = rewards[j] + 0.99 * post[j] * vn - values[j]
                        gae = torch.where(valid[j], delta + 0.99 * 0.95 * post[j] * gae, gae)
                        ad[j] = gae
                        vn = torch.where(valid[j], values[j], vn)
                    alive = (avail[:, :, 0] < 0.5) & valid
                    target = ad + values
                    model.value_norm.update(target[alive])
                    norm = model.value_norm.normalize(target)
                    adv = ((ad - ad[alive].mean()) / (ad[alive].std() + 1e-6))[alive]

                for _epoch in range(4):
                    logits, _ = play.actor(model, w, xx, uu, avail, ha0, masks, geo=gg)
                    d2 = torch.distributions.Categorical(logits=logits)
                    dif = (d2.log_prob(actions) - lp)[alive]
                    ratio = dif.exp()
                    policy_loss = -torch.minimum(ratio * adv, ratio.clamp(0.85, 1.15) * adv).mean() - 0.002 * d2.entropy()[alive].mean()
                    pred, _ = model._encode_critic(cc, hc0, masks)
                    value_loss = 0.5 * (pred[alive] - norm[alive]).square().mean()
                    opt.zero_grad()
                    (policy_loss + value_loss).backward()
                    for group in (actors, critics, [w]):
                        torch.nn.utils.clip_grad_norm_(group, 1.0, error_if_nonfinite=True)
                    opt.step()

            model.eval()
            eps1, profs1 = play.evaluate(vec, s, "init1", lib, tac, CAL_DEV, core.DEV, collect_profiles=True, model_override=(model, w.detach()))
            core.save(r1_p, dict(dev=eps1, profiles=profs1, weights=w.detach().norm(dim=0).cpu().tolist()))

        row1 = core.read(r1_p)
        def stat(eps):
            n = len(eps)
            wins = sum(e["win"] for e in eps)
            w4 = sum(int(e["w2_tick"] >= 0 and e["alive_at_w2"] >= 4) for e in eps)
            w5 = sum(int(e["w2_tick"] >= 0 and e["alive_at_w2"] == 5) for e in eps)
            loss_w4 = sum(int(e["w2_tick"] >= 0 and e["alive_at_w2"] >= 4 and e["win"] == 0) for e in eps)
            return dict(n=n, wins=wins, w2_4p=w4, w2_5p=w5, loss_w4=loss_w4)
        return dict(seed=s, usage=plan_rec["usage"], skills=[x["name"] for x in lib], base=stat(row0["dev"]), r1=stat(row1["dev"]))
    finally:
        vec.close()


if __name__ == "__main__":
    idx = int(sys.argv[1])
    out = run_one_seed(idx)
    STAGE0_ROOT.mkdir(parents=True, exist_ok=True)
    (STAGE0_ROOT / f"summary_{idx}.json").write_text(json.dumps(out, indent=2))
    print("GATE_SEED_DONE:", json.dumps(out), flush=True)
