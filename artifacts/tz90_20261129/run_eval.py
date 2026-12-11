"""Fast, warm-engine parallel native SC2 evaluator for Terran and Zerg 5v5.

Features:
- Reuses one SC2 process per worker across episodes (proven bit-exact vs cold).
- Supports --cold flag for cold-vs-warm parity audits.
- Sets PR_SET_PDEATHSIG in workers so child SC2 processes never leak on abort.
- Keeps all temp files inside /home/ubuntu/yunpan/RSI-STAR/.tmp_tz90.
- Saves rich lightweight per-episode diagnostics + optional compact step traces.
"""
import argparse
import concurrent.futures as cf
import ctypes
import gzip
import hashlib
import json
import math
import os
import random
import signal
import sys
import tempfile
import time
from argparse import Namespace
from contextlib import contextmanager
from pathlib import Path

ROOT = Path("/home/ubuntu/yunpan/RSI-STAR")
HERE = Path(__file__).resolve().parent
ADAPTER = ROOT / "SMAC_skills/sc2_skill_adapter"
SKILLS = ROOT / "SMAC_skills/skills"

# Enforce storage & network hygiene before importing pysc2/smac
TMP_ROOT = ROOT / ".tmp_tz90"
TMP_ROOT.mkdir(parents=True, exist_ok=True)
os.environ["SC2PATH"] = str(ROOT / "StarCraftII")
os.environ["TMPDIR"] = str(TMP_ROOT)
os.environ["OPENBLAS_NUM_THREADS"] = "1"
os.environ["OMP_NUM_THREADS"] = "1"
os.environ["MKL_NUM_THREADS"] = "1"
os.environ["PYTHONDONTWRITEBYTECODE"] = "1"
for _k in ("http_proxy", "https_proxy", "HTTP_PROXY", "HTTPS_PROXY", "all_proxy", "ALL_PROXY"):
    os.environ.pop(_k, None)
tempfile.tempdir = str(TMP_ROOT)

for _p in (str(HERE), str(SKILLS), str(ADAPTER)):
    if _p not in sys.path:
        sys.path.insert(0, _p)


def _set_pdeathsig():
    try:
        libc = ctypes.CDLL("libc.so.6")
        PR_SET_PDEATHSIG = 1
        libc.prctl(PR_SET_PDEATHSIG, signal.SIGTERM)
    except Exception:
        pass


def _safe_arm_dir(arm: str) -> str:
    return arm.replace(":", "__").replace("|", "_").replace("=", "-").replace("/", "_")


def _wilson(wins: int, n: int, z: float = 1.959963984540054):
    if n == 0:
        return (0.0, 0.0)
    p = wins / n
    denom = 1.0 + z * z / n
    center = (p + z * z / (2.0 * n)) / denom
    half = z * math.sqrt((p * (1.0 - p) + z * z / (4.0 * n)) / n) / denom
    return (max(0.0, center - half), min(1.0, center + half))


def _mcnemar_exact_p(b: int, c: int) -> float:
    n = b + c
    if n == 0:
        return 1.0
    k = min(b, c)
    # Two-sided exact binomial test p=0.5
    total = 0.0
    for i in range(k + 1):
        total += math.comb(n, i)
    p = min(1.0, 2.0 * total / (2 ** n))
    return p


@contextmanager
def reuse_engine(enabled: bool):
    if not enabled:
        yield
        return
    from pysc2.run_configs.platforms import Linux
    from bridge.environment import ReplayableEnv

    orig_start = Linux.start
    orig_close = ReplayableEnv.close
    holder = []

    def start(run_config, *args, **kwargs):
        if not holder:
            holder.append(orig_start(run_config, *args, **kwargs))
        return holder[0]

    def close(env):
        try:
            env.env._sc2_proc = None
        except Exception:
            pass

    Linux.start = start
    ReplayableEnv.close = close
    try:
        yield
    finally:
        Linux.start = orig_start
        ReplayableEnv.close = orig_close
        if holder:
            try:
                holder[0].close()
            except Exception:
                pass


def _run_episode(race: str, split: str, arm: str, ep_idx: int, manifest_path: str, out_dir: str,
                 save_trace: bool, save_replay: bool):
    from absl import flags
    import numpy as np
    from bridge.config import public_brief
    from bridge.environment import ReplayableEnv, audit_unit_balance
    from bridge.policy import build_request
    from bridge.feedback import action_feedback
    from bridge.runner import initial_state_digest, outcome
    from bridge.skill_runtime import manager_configuration, load_manager
    from policies import make_policy

    if not flags.FLAGS.is_parsed():
        flags.FLAGS(["tz90_eval"])

    ep_dir = Path(out_dir) / f"{ep_idx:04d}"
    res_path = ep_dir / "result.json"
    if res_path.exists():
        return json.loads(res_path.read_text(encoding="utf-8"))

    ep_dir.mkdir(parents=True, exist_ok=True)
    m = json.loads(Path(manifest_path).read_text(encoding="utf-8"))
    ep = m["episodes"][ep_idx]
    seed = ep["sc2_seed"]
    cfg = dict(m["env_args"], seed=seed, replay_dir=str(ep_dir))

    random.seed(seed)
    np.random.seed(seed)

    controller = make_policy(race, arm)
    needs_base = getattr(controller, "needs_base", race == "terran")
    man = None
    if needs_base:
        params = manager_configuration(Namespace(race_profile=race))
        man = load_manager("current")(**params["manager_kwargs"])
        man.reset()

    env = ReplayableEnv(cfg)
    try:
        env.reset_record(ep)
        env.env.scenario_brief = public_brief(cfg)
        data = env._controller.data()
        audit = audit_unit_balance(env, data)
        assert audit["passed"], f"Native audit failed on {split}/{ep_idx}"
        initial = initial_state_digest(env)

        hp, sh, prev = {}, {}, {}
        feedback = None
        rows = []
        step = 0
        errors = 0

        # Episode diagnostic accumulators
        init_spread = None
        init_roster = None
        first_ally_death = None
        first_enemy_death = None
        prev_ally_cd = {}
        ally_shots = 0
        ready_not_fire = 0
        annulus_opps = 0
        annulus_stops = 0
        med_heal_beats = 0
        med_idle_with_wounded = 0
        med_total_hp_healed = 0.0
        prev_ally_hp_map = {}

        while True:
            payload = build_request(env, data, "local", 0, hp, prev, sh, feedback)
            s = payload["state"]
            loop = s["game_loop"]

            live_allies = {k: u for k, u in s["allies"].items() if u["alive"]}
            vis_enemies = s["visible_enemies"]

            if step == 0:
                pts = [u["position"] for u in live_allies.values()]
                init_spread = round(max(math.dist(a, b) for a in pts for b in pts), 3)
                counts = {}
                for u in live_allies.values():
                    t = u["type"]
                    counts[t] = counts.get(t, 0) + 1
                init_roster = counts

            # Track shots fired since previous step
            for k, u in live_allies.items():
                cur_cd = u["weapon_cooldown_loops"]
                if k in prev_ally_cd and cur_cd > max(0.0, prev_ally_cd[k] - 8.0) + 0.3:
                    ally_shots += 1
                prev_ally_cd[k] = cur_cd
                if k in prev_ally_hp_map and u["health"] > prev_ally_hp_map[k] + 0.1:
                    med_total_hp_healed += (u["health"] - prev_ally_hp_map[k])
                prev_ally_hp_map[k] = u["health"]

            if first_ally_death is None and len(live_allies) < 5:
                first_ally_death = step

            base_acts = None
            if needs_base:
                if not man.active:
                    man.select("adaptive_focus_fire", posture="balanced")
                base_acts, _ = man.step(payload, env.n_agents)

            out = controller.act(s, base_acts.copy() if base_acts is not None else None)
            if isinstance(out, tuple):
                acts, mode = out
            else:
                acts, mode = out, arm
            acts = [int(x) for x in acts]
            masks = env.get_avail_actions()
            assert len(acts) == 5 and all(masks[i][a] for i, a in enumerate(acts)), (
                f"Illegal action on {split}/{arm}/{ep_idx} step={step}: acts={acts} masks={masks}"
            )
            if needs_base:
                man.commit_final_actions(acts)

            # Per-step diagnostic counters
            wounded_ground = [
                k for k, u in live_allies.items()
                if u["unit_type_id"] != 54 and u["health"] < u["max_health"] - 0.5
            ]
            for k, u in live_allies.items():
                i = int(k[1:])
                a_cmd = acts[i]
                uid = u["unit_type_id"]
                if uid == 54:
                    if a_cmd >= 6:
                        med_heal_beats += 1
                    elif wounded_ground:
                        med_idle_with_wounded += 1
                elif uid in (48, 51, 107):
                    rel = s["relations"][k]
                    legal_e = [e for e in vis_enemies if rel[e]["smac_attack_available"]]
                    reach_e = [e for e in vis_enemies if rel[e]["in_weapon_range"]]
                    if u["weapon_cooldown_loops"] <= 4.0 and reach_e:
                        if a_cmd in (2, 3, 4, 5):
                            ready_not_fire += 1
                    if u["weapon_cooldown_loops"] <= 4.0 and reach_e and not legal_e:
                        annulus_opps += 1
                        if a_cmd == 1:
                            annulus_stops += 1

            if save_trace:
                def _slim(units, own):
                    return {
                        k: [
                            u["unit_type_id"],
                            u["position"],
                            u["health"],
                            u.get("weapon_cooldown_loops") if own else None,
                        ]
                        for k, u in units.items()
                        if u.get("alive", True)
                    }
                rows.append([
                    step,
                    _slim(live_allies, True),
                    _slim(vis_enemies, False),
                    acts,
                    mode if isinstance(mode, str) else str(mode)[:80],
                ])

            hp = {u.tag: u.health for u in env.agents.values()}
            sh = {u.tag: u.shield for u in env.agents.values()}
            prev = {f"u{i}": str(a) for i, a in enumerate(acts)}
            _, done, info = env.step(acts)
            feedback = action_feedback(env, loop)
            errors += len(feedback["unmatched_observation_errors"]) + sum(
                len(x["observation_errors"]) for x in feedback["actors"].values()
            )
            dead_e = sum(1 for u in env.enemies.values() if u.health <= 0)
            if first_enemy_death is None and dead_e > 0:
                first_enemy_death = step + 1
            step += 1
            if done:
                break

        ally_term = [[int(u.unit_type), round(float(u.health), 2)] for u in env.agents.values()]
        enemy_term = [[int(u.unit_type), round(float(u.health), 2)] for u in env.enemies.values()]
        ally_hp_left = round(sum(max(0.0, u.health) for u in env.agents.values()), 2)
        enemy_hp_left = round(sum(max(0.0, u.health) for u in env.enemies.values()), 2)
        ally_alive_end = sum(1 for u in env.agents.values() if u.health > 0)
        enemy_alive_end = sum(1 for u in env.enemies.values() if u.health > 0)

        trace_sha = None
        if save_trace:
            tr_path = ep_dir / "trace.json.gz"
            with gzip.open(tr_path, "wt", compresslevel=2) as f:
                json.dump(rows, f, separators=(",", ":"))
            trace_sha = hashlib.sha256(tr_path.read_bytes()).hexdigest()

        replay_sha = None
        if save_replay:
            rp_path = ep_dir / "episode.SC2Replay"
            rp_path.write_bytes(env._controller.save_replay())
            replay_sha = hashlib.sha256(rp_path.read_bytes()).hexdigest()

        res = {
            "race": race,
            "split": split,
            "arm": arm,
            "index": ep_idx,
            "seed": seed,
            "scenario": ep["sha256"],
            "initial": initial,
            "outcome": outcome(info, env),
            "battle_won": bool(info.get("battle_won", False)),
            "steps": step,
            "errors": errors,
            "init_spread": init_spread,
            "compact": bool(init_spread <= 6.0),
            "init_roster": init_roster,
            "ally_alive_end": ally_alive_end,
            "enemy_alive_end": enemy_alive_end,
            "ally_hp_left": ally_hp_left,
            "enemy_hp_left": enemy_hp_left,
            "first_ally_death": first_ally_death,
            "first_enemy_death": first_enemy_death,
            "ally_shots": ally_shots,
            "ready_not_fire": ready_not_fire,
            "annulus_opps": annulus_opps,
            "annulus_stops": annulus_stops,
            "med_heal_beats": med_heal_beats,
            "med_idle_with_wounded": med_idle_with_wounded,
            "med_total_hp_healed": round(med_total_hp_healed, 2),
            "ally_terminal": ally_term,
            "enemy_terminal": enemy_term,
            "trace_sha": trace_sha,
            "replay_sha": replay_sha,
        }
        tmp = res_path.with_suffix(".tmp")
        tmp.write_text(json.dumps(res, ensure_ascii=False, separators=(",", ":")), encoding="utf-8")
        tmp.replace(res_path)
        return res
    finally:
        env.close()


def _worker_chunk(chunk_args):
    _set_pdeathsig()
    race, split, arm, indices, manifest_path, out_dir, warm, save_trace, save_replay = chunk_args
    results = []
    with reuse_engine(warm):
        for ep_idx in indices:
            last_err = None
            for attempt in range(4):
                try:
                    res = _run_episode(
                        race, split, arm, ep_idx, manifest_path, out_dir, save_trace, save_replay
                    )
                    results.append(res)
                    last_err = None
                    break
                except Exception as e:
                    last_err = e
                    msg = str(e).lower()
                    retryable = any(
                        w in msg
                        for w in ("timeout", "timed out", "socket", "connection", "exited", "port", "restart", "websocket")
                    )
                    if not retryable or attempt == 3:
                        raise
                    time.sleep(1.0 + attempt)
            if last_err is not None:
                raise last_err
    return results


def summarize_arm(results, baseline_map=None):
    n = len(results)
    wins = sum(1 for r in results if r["outcome"] == "win")
    losses = sum(1 for r in results if r["outcome"] == "loss")
    other = n - wins - losses
    lo, hi = _wilson(wins, n)
    comp = [r for r in results if r["compact"]]
    spr = [r for r in results if not r["compact"]]
    comp_w = sum(1 for r in comp if r["outcome"] == "win")
    spr_w = sum(1 for r in spr if r["outcome"] == "win")

    line = (
        f"wins={wins}/{n} ({100*wins/max(1,n):.2f}%, 95%CI [{100*lo:.1f}%, {100*hi:.1f}%]) "
        f"L={losses} D/T={other} | compact={comp_w}/{len(comp)} ({100*comp_w/max(1,len(comp)):.1f}%) "
        f"spread={spr_w}/{len(spr)} ({100*spr_w/max(1,len(spr)):.1f}%)"
    )
    paired = None
    if baseline_map is not None:
        rescued = 0
        lost = 0
        both_w = 0
        both_l = 0
        for r in results:
            b = baseline_map.get(r["index"])
            if b is None:
                continue
            bw = b["outcome"] == "win"
            cw = r["outcome"] == "win"
            if cw and not bw:
                rescued += 1
            elif bw and not cw:
                lost += 1
            elif cw and bw:
                both_w += 1
            else:
                both_l += 1
        net = rescued - lost
        p_val = _mcnemar_exact_p(rescued, lost)
        paired = {
            "rescued": rescued,
            "lost": lost,
            "net": net,
            "both_win": both_w,
            "both_loss": both_l,
            "mcnemar_p": round(p_val, 5),
        }
        line += f" | vs_base: +{rescued} -{lost} (net {net:+d}, p={p_val:.4f})"
    return line, paired


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--race", required=True, choices=["terran", "zerg"])
    ap.add_argument("--split", required=True)
    ap.add_argument("--arm", required=True)
    ap.add_argument("--compare-to", default=None, help="Optional baseline arm name on same split")
    ap.add_argument("--start", type=int, default=0)
    ap.add_argument("--count", type=int, default=None)
    ap.add_argument("--workers", type=int, default=16)
    ap.add_argument("--cold", action="store_true")
    ap.add_argument("--trace", action="store_true")
    ap.add_argument("--replay", action="store_true")
    ap.add_argument("--out-tag", default=None, help="Override directory name under runs/<split>/")
    args = ap.parse_args()

    manifest_path = HERE / "manifests" / f"{args.split}.json"
    m = json.loads(manifest_path.read_text(encoding="utf-8"))
    total_eps = len(m["episodes"])
    end = total_eps if args.count is None else min(total_eps, args.start + args.count)
    indices = list(range(args.start, end))

    tag = args.out_tag or _safe_arm_dir(args.arm)
    out_dir = HERE / "runs" / args.split / tag
    out_dir.mkdir(parents=True, exist_ok=True)

    todo = [i for i in indices if not (out_dir / f"{i:04d}" / "result.json").exists()]
    t0 = time.time()
    print(
        f"[{args.race}/{args.split}/{tag}] total={len(indices)} todo={len(todo)} "
        f"workers={args.workers} warm={not args.cold}",
        flush=True,
    )

    if todo:
        n_workers = max(1, min(args.workers, len(todo)))
        chunks = [todo[k::n_workers] for k in range(n_workers)]
        chunk_args = [
            (args.race, args.split, args.arm, ch, str(manifest_path), str(out_dir), not args.cold, args.trace, args.replay)
            for ch in chunks
            if ch
        ]
        done_count = 0
        with cf.ProcessPoolExecutor(max_workers=len(chunk_args)) as pool:
            futs = [pool.submit(_worker_chunk, ca) for ca in chunk_args]
            for f in cf.as_completed(futs):
                res_list = f.result()
                done_count += len(res_list)
                print(
                    f"  chunk done ({done_count}/{len(todo)}, elapsed={time.time()-t0:.1f}s)",
                    flush=True,
                )

    results = [
        json.loads((out_dir / f"{i:04d}" / "result.json").read_text(encoding="utf-8"))
        for i in indices
    ]

    baseline_map = None
    if args.compare_to:
        b_dir = HERE / "runs" / args.split / _safe_arm_dir(args.compare_to)
        if b_dir.exists():
            baseline_map = {}
            for i in indices:
                p = b_dir / f"{i:04d}" / "result.json"
                if p.exists():
                    baseline_map[i] = json.loads(p.read_text(encoding="utf-8"))

    line, paired = summarize_arm(results, baseline_map)
    elapsed = time.time() - t0
    print(f"SUMMARY [{args.race}/{args.split}/{tag}] ({elapsed:.1f}s): {line}", flush=True)

    summary = {
        "race": args.race,
        "split": args.split,
        "arm": args.arm,
        "tag": tag,
        "n": len(results),
        "wins": sum(1 for r in results if r["outcome"] == "win"),
        "win_rate": round(sum(1 for r in results if r["outcome"] == "win") / max(1, len(results)), 5),
        "paired_vs": args.compare_to,
        "paired": paired,
        "elapsed_sec": round(elapsed, 2),
    }
    (out_dir / "summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
