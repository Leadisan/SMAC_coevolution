"""Stage-0 Pre-Registration Calibration Probe for SMACv2 P12 Two-Wave Attrition Task.

Uses ONLY CALIBFIRST = 24000000 (strictly disjoint from P12 DEV/TRAIN/ID/OOD panels).
"""
from __future__ import annotations

from pathlib import Path
import json
import sys
import numpy as np
import torch
import torch.nn.functional as F

ROOT = Path("/home/ubuntu/yunpan/RSI-STAR")
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from paper_coev.smac_p12.vec import StrictVec
from paper_coev.coev_v41.networks_v41 import load_v41_model

torch.set_num_threads(1)
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

CALIBFIRST = 24000000
CALIB_N = 32
N_ENVS = 8
OUT_DIR = ROOT / "paper_coev/runs/smac_p12_stage0"

CK_TIERS = {
    "bc_20k": lambda idx: ROOT / f"paper_coev/runs/bicoskill_v15/seed_{idx}/k0/bc_20k/gen_bc_init.pt",
    "ppo_580k": lambda idx: ROOT / f"paper_coev/runs/bicoskill_v15_gpt/seed_{idx}/arm_geneq/ppo_580k/model_final.pt",
}


def make_two_wave_panel(k: int, geom: str = "g1") -> dict:
    """Exogenous Two-Wave Sequential Attrition 2s2z1c (zero scripted skill unlocks)."""
    rng = np.random.default_rng(k)
    far = (k % 4) >= 2
    stalker_lead = (k % 2) == 0
    cy = float(rng.uniform(13.0, 19.0))
    side = float(rng.choice([-1.0, 1.0]))

    if geom in ("g13_d25", "g13_2c", "g13_close"):
        vanguard = "stalker" if stalker_lead else "zealot"
        rear_pool = ["stalker", "zealot", "colossus"] if stalker_lead else ["stalker", "stalker", "colossus"]
        ally_team = [vanguard, "zealot"] + rng.permutation(rear_pool).tolist()
        fwd_cx = 21.4
        fwd_pos = np.array([
            [fwd_cx + rng.uniform(-0.2, 0.2), cy - 0.65 + rng.uniform(-0.15, 0.15)],
            [fwd_cx - 0.2 + rng.uniform(-0.2, 0.2), cy + 0.65 + rng.uniform(-0.15, 0.15)],
        ])
        rear_cx = 2.4 if far else 3.6
        rear_dy = rng.uniform(9.8, 11.2) if far else rng.uniform(6.8, 8.2)
        rear_center = np.array([rear_cx, np.clip(cy + side * rear_dy, 3.8, 28.2)])
        for _ in range(1000):
            rear_pos = rear_center + rng.uniform([-0.8, -1.5], [0.8, 1.5], (3, 2))
            rear_pos[:, 0] = np.clip(rear_pos[:, 0], 2.2, 5.8)
            rear_pos[:, 1] = np.clip(rear_pos[:, 1], 3.0, 29.0)
            if (np.linalg.norm(rear_pos[:, None] - rear_pos[None, :], axis=2) + 5 * np.eye(3)).min() > 1.4:
                break
        w1_cnt = 3
        if geom == "g13_d25":
            deadline = 25
            enemy_team = ["zealot", "zealot", "stalker", "colossus", "stalker"]
            w2_x, w2_y = 13.5, float(np.clip(cy - side * rng.uniform(2.5, 3.8), 3.8, 28.2))
        elif geom == "g13_close":
            deadline = 28
            enemy_team = ["zealot", "zealot", "stalker", "colossus", "stalker"]
            w2_x, w2_y = 11.5, float(np.clip(cy - side * rng.uniform(2.0, 3.2), 3.8, 28.2))
        else:  # g13_2c: Wave 2 = 2 Enemy Colossi siege boss wave!
            deadline = 30
            enemy_team = ["zealot", "zealot", "stalker", "colossus", "colossus"]
            w2_x, w2_y = 15.5, float(np.clip(cy - side * rng.uniform(3.2, 4.6), 3.8, 28.2))
        enemy_pos = np.array([
            [22.7 + rng.uniform(-0.15, 0.15), cy - 0.85 + rng.uniform(-0.15, 0.15)],
            [22.7 + rng.uniform(-0.15, 0.15), cy + 0.85 + rng.uniform(-0.15, 0.15)],
            [23.3 + rng.uniform(-0.2, 0.2), cy + rng.uniform(-0.2, 0.2)],
            [w2_x + rng.uniform(-0.3, 0.3), w2_y],
            [w2_x + 0.8 + rng.uniform(-0.3, 0.3), np.clip(w2_y + side * 1.3, 3.5, 28.5)],
        ])
    else:
        raise ValueError(geom)

    return dict(
        seed=k,
        ally_team=ally_team,
        enemy_team=enemy_team,
        ally_start_positions=np.vstack([fwd_pos, rear_pos]).tolist(),
        enemy_start_positions=enemy_pos.tolist(),
        wave2=dict(wave1_count=w1_cnt, deadline=deadline),
        meta=dict(seed=k, far=far, vanguard=("stalker" if stalker_lead else "zealot"), geom=geom),
    )


@torch.no_grad()
def eval_tier(tier_name: str, geom: str) -> dict:
    vec = StrictVec(N_ENVS, base_seed=94000 + (sum(ord(c) for c in geom) % 900))
    try:
        all_eps = []
        for idx in (8100, 8200, 8300):
            net, _ = load_v41_model(CK_TIERS[tier_name](idx), device)
            net.eval()
            for j in range(0, CALIB_N, N_ENVS):
                for i, c in enumerate(vec.parents):
                    c.send(("eval_reset", (make_two_wave_panel(CALIBFIRST + j + i, geom=geom), True)))
                rows = [c.recv() for c in vec.parents]
                o = np.stack([r[0] for r in rows])
                av = np.stack([r[2] for r in rows])
                meta = [dict(r[3], base_idx=idx) for r in rows]

                live = list(range(N_ENVS))
                hist = torch.zeros((1, N_ENVS * 5, net.hidden_dim), device=device)
                last = torch.zeros((N_ENVS * 5, 11), device=device)
                for i in range(N_ENVS):
                    meta[i].update(w2_spawn_tick=-1, alive_at_w2=0, w1_kills_at_w2=0, win=0, ticks=0, timeout=0)

                for tick in range(vec.episode_limit):
                    x = net.build_actor_input(torch.as_tensor(o, device=device).reshape(-1, 92), last, None)
                    logits, hist = net._encode_actor(x[None], hist, None)
                    masked = logits[0].masked_fill(torch.as_tensor(av, device=device).reshape(-1, 11) < 0.5, -1e9)
                    act = masked.argmax(-1)
                    last = F.one_hot(act, 11).float()
                    act_np = act.cpu().numpy().reshape(N_ENVS, 5)
                    for i in live:
                        vec.parents[i].send(("step", act_np[i].tolist()))
                    res = [vec.parents[i].recv() for i in live]
                    for i, (oo, _, aa, rew, done, info) in zip(live.copy(), res):
                        if meta[i]["w2_spawn_tick"] < 0 and info.get("wave2_spawned", 0) == 1:
                            meta[i]["w2_spawn_tick"] = int(info.get("wave2_tick", tick + 1))
                            meta[i]["alive_at_w2"] = int(5 - info.get("dead_allies", 0))
                            meta[i]["w1_kills_at_w2"] = int(info.get("dead_enemies", 0))
                        if done:
                            meta[i]["win"] = int(info.get("battle_won", False))
                            meta[i]["ticks"] = tick + 1
                            meta[i]["timeout"] = int(tick + 1 >= vec.episode_limit and not info.get("battle_won", False) and info.get("dead_allies", 0) < 5)
                            meta[i]["final_alive"] = int(5 - info.get("dead_allies", 5))
                            meta[i]["dead_enemies"] = int(info.get("dead_enemies", 0))
                            live.remove(i)
                        else:
                            o[i], av[i] = oo, aa
                    if not live:
                        break
                all_eps.extend(meta)

        n = len(all_eps)
        wins = sum(e["win"] for e in all_eps)
        timeouts = sum(e["timeout"] for e in all_eps)
        w2_any = sum(e["w2_spawn_tick"] >= 0 for e in all_eps)
        w2_4p = sum(e["w2_spawn_tick"] >= 0 and e["alive_at_w2"] >= 4 for e in all_eps)
        w2_5p = sum(e["w2_spawn_tick"] >= 0 and e["alive_at_w2"] == 5 for e in all_eps)
        w2_cleared_4p = sum(e["w2_spawn_tick"] >= 0 and e["alive_at_w2"] >= 4 and e["w1_kills_at_w2"] == 3 for e in all_eps)
        w2_4p_losses = sum(e["w2_spawn_tick"] >= 0 and e["alive_at_w2"] >= 4 and e["win"] == 0 for e in all_eps)
        w2_ticks = [e["w2_spawn_tick"] for e in all_eps if e["w2_spawn_tick"] >= 0]
        summary = dict(
            tier=tier_name,
            geom=geom,
            n=n,
            wins=wins,
            win_pct=round(100.0 * wins / n, 2),
            timeouts=timeouts,
            w2_spawned_pct=round(100.0 * w2_any / n, 2),
            w2_reach_4p=w2_4p,
            w2_reach_4p_pct=round(100.0 * w2_4p / n, 2),
            w2_cleared_4p_pct=round(100.0 * w2_cleared_4p / n, 2),
            w2_reach_5p_pct=round(100.0 * w2_5p / n, 2),
            loss_given_w2_4p_pct=round(100.0 * w2_4p_losses / max(1, w2_4p), 2),
            mean_w2_tick=round(float(np.mean(w2_ticks)), 2) if w2_ticks else -1.0,
            mean_ep_ticks=round(float(np.mean([e["ticks"] for e in all_eps])), 2),
            by_seed={
                idx: dict(
                    wins=sum(e["win"] for e in all_eps if e["base_idx"] == idx),
                    w2_4p=sum(e["w2_spawn_tick"] >= 0 and e["alive_at_w2"] >= 4 for e in all_eps if e["base_idx"] == idx),
                )
                for idx in (8100, 8200, 8300)
            },
        )
        print("SUMMARY:", json.dumps(summary), flush=True)
        return summary
    finally:
        vec.close()


if __name__ == "__main__":
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    tier = sys.argv[1]
    geom = sys.argv[2]
    res = eval_tier(tier, geom)
    (OUT_DIR / f"tw_{tier}_{geom}.json").write_text(json.dumps(res, indent=2))
