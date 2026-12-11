"""Clean GPU launcher for recent official SMACv2 baselines: DMAWM (ICML 2026) and R3DM (ICML 2025).

Uses the exact frozen upstream repositories in baselines/repos/{dmawm,r3dm} with ZERO modifications
to upstream source files, injects FilteredSMACv2Env (clean baselines/repos/smacv2, smacv2_original,
main or generalization study), disables WandB, logs local JSONL metrics (separating real env steps
from imagination steps for DMAWM, and counting pretrain + main steps for R3DM), and saves clean
checkpoints consumable by baselines/eval_official_on_panel.py.
"""
from __future__ import annotations

import argparse
import ast
import copy
import json
import os
import sys
import time
from pathlib import Path
from types import SimpleNamespace
from typing import Any, Dict, List, Optional

import numpy as np
import torch
from ruamel.yaml import YAML

BASE_ROOT = Path(__file__).resolve().parent
PROJECT_ROOT = BASE_ROOT.parent
if str(BASE_ROOT) not in sys.path:
    sys.path.insert(0, str(BASE_ROOT))

from common import digest, runtime_env, save
from ood_benchmark import FilteredSMACv2Env
from resource_gate import require_idle


def _deep_update(dst: Dict[str, Any], src: Dict[str, Any]) -> Dict[str, Any]:
    out = copy.deepcopy(dst)
    for k, v in src.items():
        if isinstance(v, dict) and isinstance(out.get(k), dict):
            out[k] = _deep_update(out[k], v)
        else:
            out[k] = copy.deepcopy(v)
    return out


class _DotDict(dict):
    def __getattr__(self, k: str) -> Any:
        try:
            return self[k]
        except KeyError as exc:
            raise AttributeError(k) from exc

    def __setattr__(self, k: str, v: Any) -> None:
        self[k] = v


def _to_dot(d: Any) -> Any:
    if isinstance(d, dict):
        return _DotDict({k: _to_dot(v) for k, v in d.items()})
    return d


class _JSONLWriter:
    def __init__(self, path: Path):
        self.path = Path(path)
        self.path.parent.mkdir(parents=True, exist_ok=True)

    def write(self, record: Dict[str, Any]) -> None:
        with self.path.open("a", encoding="utf-8") as f:
            f.write(json.dumps(record, sort_keys=True) + "\n")


# ---------------------------------------------------------------------------
# DMAWM (ICML 2026) Configuration & Filtered Environment Adapter
# ---------------------------------------------------------------------------

def build_dmawm_config(
    race: str,
    study: str,
    steps: int,
    seed: int,
    device: str,
    output: Path,
    workers: int = 8,
    eval_workers: int = 2,
    imagination_steps: int = 4,
    replay_capacity: int = 250_000,
) -> Dict[str, Any]:
    src = BASE_ROOT / "repos/dmawm"
    y = YAML(typ="safe")
    trainer_cfg = y.load((src / "configs/trainer_configs/dreamer.yaml").read_text(encoding="utf-8"))
    env_cfg = y.load((src / "configs/env_configs/smacv2.yaml").read_text(encoding="utf-8"))
    cfg = _deep_update(trainer_cfg, env_cfg)
    cfg["seed"] = int(seed)
    cfg["name"] = f"dmawm_{race}_{study}_s{seed}"
    cfg["env"] = "smacv2"
    cfg["trainer"] = "dreamer"
    cfg["logdir"] = str(output)
    cfg["use_eval"] = True
    cfg["device"]["cuda"] = (device != "cpu")
    cfg["device"]["torch_threads"] = 1
    cfg["env_args"]["map_name"] = f"{race}_5_vs_5"
    cfg["env_args"]["use_absorbing_state"] = True
    cfg["env_args"]["trailing_absorbing_state_length"] = 2
    cfg["env_args"]["race"] = race
    cfg["env_args"]["study"] = study
    cfg["replay"]["capacity"] = int(replay_capacity)
    cfg["critic"]["use_critic_transformer"] = True
    cfg["train"]["share_actors"] = True
    cfg["train"]["share_critics"] = True
    cfg["train"]["imagination_steps"] = int(imagination_steps)
    cfg["train"]["num_env_steps"] = int(steps)
    cfg["train"]["n_rollout_threads"] = int(workers)
    cfg["train"]["parallel_rollout"] = (int(workers) > 1)
    cfg["train"]["prefill_steps"] = min(5000, max(256, int(steps) // 10))
    cfg["train"]["checkpoint"]["save_interval"] = min(int(steps), 50_000)
    cfg["eval"]["n_rollout_threads"] = int(eval_workers)
    cfg["eval"]["parallel_rollout"] = (int(eval_workers) > 1)
    cfg["eval"]["eval_interval"] = min(int(steps), 20_000)
    cfg["eval"]["eval_episode_num"] = 32
    cfg["logging"]["use_wandb"] = False
    cfg["logging"]["log_interval"] = min(int(steps), 5_000)
    return cfg


def _make_filtered_dmawm_env(config: Any, index: int):
    """Top-level picklable factory injecting FilteredSMACv2Env into DMAWM's SMACv2Wrapper."""
    dmawm_src = str(BASE_ROOT / "repos/dmawm")
    if dmawm_src not in sys.path:
        sys.path.insert(0, dmawm_src)
    if str(BASE_ROOT) not in sys.path:
        sys.path.insert(0, str(BASE_ROOT))
    from envs.smacv2_wrapper import SMACv2Wrapper

    race = str(config.env_args.get("race", config.env_args.map_name.split("_")[0]))
    study = str(config.env_args.get("study", "main"))
    use_abs = bool(config.env_args.get("use_absorbing_state", True))
    trail_len = int(config.env_args.get("trailing_absorbing_state_length", 2))
    seed = (int(config.seed) + int(index)) % 10000

    class _FilteredDMAWMWrapper(SMACv2Wrapper):
        def __init__(self):
            self.env = FilteredSMACv2Env(
                race=race,
                study=study,
                suite="train",
                seed=seed,
                env_balance="smacv2_original",
            )
            env_info = self.env.get_env_info()
            self.n_actions = env_info["n_actions"]
            self.n_agents = env_info["n_agents"]
            self.obs_shape = (env_info["obs_shape"],)
            self.episode_limit = self.env.episode_limit
            self.use_absorbing_state = use_abs
            self.trailing_absorbing_state_length = trail_len
            self.is_trailing_absorbing_state = False
            self.cur_absorbing_state_length = -1
            self.absorbing_obs = np.zeros(self.obs_shape, dtype=np.float32)
            self.absorbing_avail_actions = [0] * self.n_actions
            self.absorbing_avail_actions[0] = 1
            self.absorbing_agent_mask = np.zeros((self.n_agents, 1))
            self.absorbing_rewards = np.zeros((self.n_agents, 1))

        def reset(self, seed=None, options=None):
            self.env.reset()
            obss = self.get_obs()
            avail_actions = self.get_avail_actions()
            if self.use_absorbing_state:
                self.is_trailing_absorbing_state = False
                self.cur_absorbing_state_length = -1
            return {
                "obs": np.stack(obss, axis=0),
                "avail_actions": np.stack(avail_actions, axis=0),
                "agent_mask": self.get_agent_mask(),
                "rewards": np.zeros((self.n_agents, 1), dtype=np.float32),
                "terminated": np.array([False], dtype=bool),
                "truncated": np.array([False], dtype=bool),
                "is_first": np.array([True], dtype=bool),
                "is_trailing_absorbing_state": np.array([False], dtype=bool),
            }

    return _FilteredDMAWMWrapper()


def prepare_dmawm(cfg_dict: Dict[str, Any]) -> Dict[str, Any]:
    """Pure CPU config & model instantiation check (ZERO SC2)."""
    dmawm_src = str(BASE_ROOT / "repos/dmawm")
    if dmawm_src not in sys.path:
        sys.path.insert(0, dmawm_src)
    import elements
    from actor_critic.actor import Actor
    from actor_critic.critic import Critic
    from world_model import MAWorldModel

    cfg = elements.Config(cfg_dict)
    race = cfg_dict["env_args"]["race"]
    obs_dim = 92 if race == "protoss" else 82
    wm = MAWorldModel(cfg, (obs_dim,), 11, 5, torch.device("cpu"))
    actor = Actor(cfg, 11, torch.device("cpu"))
    critic = Critic(cfg, device=torch.device("cpu"))
    return {
        "status": "configuration_and_model_ready",
        "algorithm": "dmawm",
        "obs_dim_check": obs_dim,
        "wm_params": sum(p.numel() for p in wm.parameters()),
        "actor_params": sum(p.numel() for p in actor.parameters()),
        "critic_params": sum(p.numel() for p in critic.parameters()),
        "config": cfg_dict,
    }


def run_dmawm(args: argparse.Namespace) -> None:
    cfg_dict = build_dmawm_config(
        race=args.race,
        study=args.study,
        steps=args.steps,
        seed=args.seed,
        device=args.device,
        output=args.output,
        workers=args.workers or 8,
        eval_workers=args.eval_workers,
    )
    if args.prepare_only:
        print(json.dumps(prepare_dmawm(cfg_dict), indent=2))
        return

    gate = require_idle()
    os.environ.update(runtime_env())
    os.environ["CUDA_VISIBLE_DEVICES"] = "" if args.device == "cpu" else str(args.device)
    for k in list(os.environ):
        if k.lower() in ("http_proxy", "https_proxy", "all_proxy"):
            os.environ.pop(k)

    args.output.mkdir(parents=True, exist_ok=False)
    save(args.output / "configuration.json", cfg_dict)
    save(args.output / "gate.json", gate)

    dmawm_src = str(BASE_ROOT / "repos/dmawm")
    if dmawm_src not in sys.path:
        sys.path.insert(0, dmawm_src)
    import elements
    import trainers.dreamer_trainer as dt_mod
    from utils.tools import set_seed

    cfg = elements.Config(cfg_dict)
    cfg.save(elements.Path(str(args.output / "config.yaml")))
    set_seed(cfg)

    # Inject FilteredSMACv2Env factory without modifying upstream repos/dmawm
    orig_make_env = dt_mod.make_env
    dt_mod.make_env = _make_filtered_dmawm_env
    metrics_writer = _JSONLWriter(args.output / "training_metrics.jsonl")
    imagination_counter = {"imagined_env_steps": 0, "imagine_calls": 0}

    def _jsonl_handle(summaries):
        if not summaries:
            return
        step = max(int(s) for s, _, _ in summaries)
        row = {
            "real_env_steps": step,
            "imagination_steps_total": int(imagination_counter["imagined_env_steps"]),
            "imagine_calls": int(imagination_counter["imagine_calls"]),
        }
        for _, k, v in summaries:
            if isinstance(v, np.ndarray) and v.ndim == 0:
                row[k] = float(v)
        metrics_writer.write(row)

    t0 = time.monotonic()
    try:
        trainer = dt_mod.DreamerTrainer(cfg)
        trainer.logger.output_handles.append(_jsonl_handle)

        # Wrap wm.imagine to accurately audit imagination rollout steps separately from real steps
        orig_imagine = trainer.wm.imagine

        def _audited_imagine(actors, init_latent):
            out = orig_imagine(actors, init_latent)
            deter = out["deter"]  # (H+1, B, N, D)
            imagined_steps = int(max(0, deter.shape[0] - 1) * deter.shape[1])
            imagination_counter["imagined_env_steps"] += imagined_steps
            imagination_counter["imagine_calls"] += 1
            return out

        trainer.wm.imagine = _audited_imagine
        trainer.train()
        # Ensure final checkpoint is saved regardless of save_interval alignment
        trainer.checkpoint.save()
        real_steps = int(trainer.step)
    finally:
        dt_mod.make_env = orig_make_env

    save(
        args.output / "training_exit.json",
        {
            "status": "training_loop_returned",
            "algorithm": "dmawm",
            "real_env_steps": real_steps,
            "imagination_steps_total": int(imagination_counter["imagined_env_steps"]),
            "imagine_calls": int(imagination_counter["imagine_calls"]),
            "checkpoint_dir": str(args.output / "ckpt"),
            "wall_clock_sec": round(time.monotonic() - t0, 2),
            "paper_evaluation_complete": False,
            "config_hash": digest(cfg_dict),
        },
    )


# ---------------------------------------------------------------------------
# R3DM (ICML 2025) Configuration & Runner
# ---------------------------------------------------------------------------

def build_r3dm_config(
    race: str,
    study: str,
    steps: int,
    seed: int,
    device: str,
    output: Path,
    evaluate_freq: int = 20_000,
) -> Dict[str, Any]:
    src = BASE_ROOT / "repos/r3dm/ACORM_QMIX"
    defaults: Dict[str, Any] = {}
    for node in ast.walk(ast.parse((src / "main.py").read_text(encoding="utf-8"))):
        if not isinstance(node, ast.Call) or not isinstance(node.func, ast.Attribute) or node.func.attr != "add_argument":
            continue
        if not node.args or not isinstance(node.args[0], ast.Constant):
            continue
        name = str(node.args[0].value).lstrip("-").replace("-", "_")
        if "token" in name or "key" in name:
            continue
        for kw in node.keywords:
            if kw.arg == "default":
                try:
                    defaults[name] = ast.literal_eval(kw.value)
                except ValueError:
                    if isinstance(kw.value, ast.Call) and isinstance(kw.value.func, ast.Name) and kw.value.func.id in ("int", "float"):
                        defaults[name] = {"int": int, "float": float}[kw.value.func.id](ast.literal_eval(kw.value.args[0]))

    y = YAML(typ="safe")
    dyn_cfg = y.load((src / "configs/dyn_config.yaml").read_text(encoding="utf-8"))
    env_yaml = y.load((src / f"configs/{race}_5_vs_5.yaml").read_text(encoding="utf-8"))
    dyn_cfg = _deep_update(dyn_cfg, env_yaml["intrinsic"])
    # Documented compatibility override from BASELINE_LOCK.json (borrowed from protoss_10_vs_11)
    dyn_cfg["reward_imagine_steps"] = 2

    defaults.update(
        algorithm="R3DM",
        agent_net="Agent_Embedding",
        env_name=f"{race}_5_vs_5",
        race=race,
        study=study,
        max_train_steps=int(steps),
        evaluate_freq=min(int(steps), int(evaluate_freq)),
        evaluate_times=32,
        seed=int(seed),
        device="cpu" if device == "cpu" else "cuda:0",
        wandb=False,
        tb_plot=False,
        sns_plot=False,
        render=False,
        intrinsic_reward=True,
        save_path=str(output / "result"),
        model_path=str(output / "models"),
        agent_embed_pretrain_epochs=120,
        recl_pretrain_epochs=100,
        obs_text_dim=4096,
    )
    defaults["epsilon_decay"] = (defaults["epsilon"] - defaults["epsilon_min"]) / defaults["epsilon_decay_steps"]
    return {"args": defaults, "dyn_config": dyn_cfg}


def prepare_r3dm(cfg_bundle: Dict[str, Any]) -> Dict[str, Any]:
    """Pure CPU config & R3DM_Agent instantiation check (ZERO SC2)."""
    r3dm_src = str(BASE_ROOT / "repos/r3dm/ACORM_QMIX")
    if r3dm_src not in sys.path:
        sys.path.insert(0, r3dm_src)
    from algorithm.r3dm import R3DM_Agent

    a = copy.deepcopy(cfg_bundle["args"])
    race = a["race"]
    obs_dim = 92 if race == "protoss" else 82
    state_dim = 130 if race == "protoss" else 120
    a.update(N=5, obs_dim=obs_dim, state_dim=state_dim, action_dim=11, episode_limit=120, device="cpu")
    agent = R3DM_Agent(SimpleNamespace(**a), _to_dot(cfg_bundle["dyn_config"]), {"obs_shape": obs_dim, "n_actions": 11})
    return {
        "status": "configuration_and_model_ready",
        "algorithm": "r3dm",
        "q_net_params": sum(p.numel() for p in agent.eval_Q_net.parameters()),
        "wm_params": sum(p.numel() for p in agent.wm.parameters()),
        "config": cfg_bundle,
    }


def run_r3dm(args: argparse.Namespace) -> None:
    cfg_bundle = build_r3dm_config(
        race=args.race,
        study=args.study,
        steps=args.steps,
        seed=args.seed,
        device=args.device,
        output=args.output,
    )
    if args.prepare_only:
        print(json.dumps(prepare_r3dm(cfg_bundle), indent=2))
        return

    gate = require_idle()
    os.environ.update(runtime_env())
    os.environ["CUDA_VISIBLE_DEVICES"] = "" if args.device == "cpu" else str(args.device)
    for k in list(os.environ):
        if k.lower() in ("http_proxy", "https_proxy", "all_proxy"):
            os.environ.pop(k)

    args.output.mkdir(parents=True, exist_ok=False)
    save(args.output / "configuration.json", cfg_bundle)
    save(args.output / "gate.json", gate)

    r3dm_src = str(BASE_ROOT / "repos/r3dm/ACORM_QMIX")
    if r3dm_src not in sys.path:
        sys.path.insert(0, r3dm_src)
    from algorithm.r3dm import R3DM_Agent
    from util.replay_buffer import ReplayBuffer

    a_dict = copy.deepcopy(cfg_bundle["args"])
    a_dict["device"] = "cpu" if args.device == "cpu" else "cuda:0"
    torch.set_num_threads(1)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)

    env = FilteredSMACv2Env(
        race=args.race,
        study=args.study,
        suite="train",
        seed=args.seed,
        env_balance="smacv2_original",
    )
    metrics_writer = _JSONLWriter(args.output / "training_metrics.jsonl")
    t0 = time.monotonic()
    try:
        env_info = env.get_env_info()
        a_dict["N"] = int(env_info["n_agents"])
        a_dict["obs_dim"] = int(env_info["obs_shape"])
        a_dict["state_dim"] = int(env_info["state_shape"])
        a_dict["action_dim"] = int(env_info["n_actions"])
        a_dict["episode_limit"] = int(env_info["episode_limit"])
        r_args = SimpleNamespace(**a_dict)
        dyn_cfg = _to_dot(cfg_bundle["dyn_config"])

        agent = R3DM_Agent(r_args, dyn_cfg, env_info)
        replay = ReplayBuffer(r_args, r_args.buffer_size)

        epsilon = float(r_args.epsilon)
        real_env_steps = 0
        pretrain_env_steps = 0
        main_rl_steps = 0
        embed_pre_ep = 0
        recl_pre_ep = 0
        next_eval_at = int(r_args.evaluate_freq)
        next_save_at = 100_000

        def _save_r3dm_ckpt(tag: str) -> Path:
            cdir = args.output / "models" / tag
            cdir.mkdir(parents=True, exist_ok=True)
            cfile = cdir / "r3dm_checkpoint.pt"
            torch.save(
                {
                    "algorithm": "r3dm",
                    "args": a_dict,
                    "dyn_config": cfg_bundle["dyn_config"],
                    "env_info": env_info,
                    "eval_Q_net": agent.eval_Q_net.state_dict(),
                    "role_embedding_net": agent.RECL.role_embedding_net.state_dict(),
                    "agent_embedding_net": agent.RECL.agent_embedding_net.state_dict(),
                    "eval_mix_net": agent.eval_mix_net.state_dict(),
                    "real_env_steps": real_env_steps,
                    "pretrain_env_steps": pretrain_env_steps,
                    "main_rl_steps": main_rl_steps,
                },
                cfile,
            )
            return cfile

        def _run_episode(evaluate: bool = False):
            nonlocal epsilon
            env.reset()
            agent.eval_Q_net.rnn_hidden = None
            agent.RECL.agent_embedding_net.rnn_hidden = None
            last_oh = np.zeros((r_args.N, r_args.action_dim), dtype=np.float32)
            ep_ret = 0.0
            won = False
            steps_taken = 0
            for step_i in range(r_args.episode_limit):
                obs_n = env.get_obs()
                s = env.get_state()
                avail_n = env.get_avail_actions()
                eps = 0.0 if evaluate else epsilon
                role_emb = agent.get_role_embedding(obs_n, last_oh)
                a_n = agent.choose_action(obs_n, last_oh, role_emb, avail_n, eps)
                r, done, info = env.step(a_n)
                steps_taken = step_i + 1
                ep_ret += float(r)
                won = bool(done and info.get("battle_won", False))
                if not evaluate:
                    dw = bool(done and (step_i + 1 != r_args.episode_limit))
                    replay.store_transition(step_i, obs_n, s, avail_n, last_oh, a_n, r, dw)
                    epsilon = max(float(r_args.epsilon_min), epsilon - float(r_args.epsilon_decay))
                last_oh = np.eye(r_args.action_dim, dtype=np.float32)[a_n]
                if done:
                    break
            if not evaluate:
                obs_n = env.get_obs()
                s = env.get_state()
                avail_n = env.get_avail_actions()
                replay.store_last_step(steps_taken, obs_n, s, avail_n, last_oh)
            return won, ep_ret, steps_taken

        while real_env_steps < int(r_args.max_train_steps):
            won, ep_ret, ep_steps = _run_episode(evaluate=False)
            real_env_steps += ep_steps
            if embed_pre_ep < int(r_args.agent_embed_pretrain_epochs):
                pretrain_env_steps += ep_steps
                if replay.current_size >= int(r_args.batch_size):
                    embed_pre_ep += 1
                    agent.pretrain_agent_embedding(replay)
                    for _ in range(int(dyn_cfg.iterations)):
                        agent.train_world_models(replay_buffer=replay, soft_update=False)
            elif recl_pre_ep < int(r_args.recl_pretrain_epochs):
                pretrain_env_steps += ep_steps
                recl_pre_ep += 1
                agent.pretrain_recl(replay)
                for _ in range(int(dyn_cfg.iterations)):
                    agent.train_world_models(replay_buffer=replay)
            else:
                main_rl_steps += ep_steps
                if replay.current_size >= int(r_args.batch_size):
                    train_m = agent.train(replay, main_rl_steps)
                    if real_env_steps >= next_eval_at:
                        wins_e = 0
                        rets_e = 0.0
                        for _ in range(int(r_args.evaluate_times)):
                            w_e, r_e, _ = _run_episode(evaluate=True)
                            wins_e += int(w_e)
                            rets_e += r_e
                        wr = wins_e / max(1, int(r_args.evaluate_times))
                        metrics_writer.write(
                            {
                                "real_env_steps": real_env_steps,
                                "pretrain_env_steps": pretrain_env_steps,
                                "main_rl_steps": main_rl_steps,
                                "eval_battle_won_mean": wr,
                                "eval_return_mean": rets_e / max(1, int(r_args.evaluate_times)),
                                **{
                                    f"train/{k}": float(v.item() if hasattr(v, "item") else v)
                                    for k, v in train_m.items()
                                    if isinstance(v, (int, float, np.number)) or (hasattr(v, "numel") and v.numel() == 1) or (isinstance(v, np.ndarray) and v.size == 1)
                                },
                            }
                        )
                        next_eval_at += int(r_args.evaluate_freq)
                    if real_env_steps >= next_save_at:
                        _save_r3dm_ckpt(f"step_{real_env_steps}")
                        next_save_at += 100_000

        ckpt_file = _save_r3dm_ckpt("final")
    finally:
        env.close()

    save(
        args.output / "training_exit.json",
        {
            "status": "training_loop_returned",
            "algorithm": "r3dm",
            "real_env_steps": real_env_steps,
            "pretrain_env_steps": pretrain_env_steps,
            "main_rl_steps": main_rl_steps,
            "checkpoint_path": str(ckpt_file),
            "wall_clock_sec": round(time.monotonic() - t0, 2),
            "paper_evaluation_complete": False,
            "config_hash": digest(cfg_bundle),
        },
    )


def main() -> None:
    p = argparse.ArgumentParser(description="Clean GPU launcher for DMAWM (ICML 2026) and R3DM (ICML 2025)")
    p.add_argument("algorithm", choices=["dmawm", "r3dm"])
    p.add_argument("--race", choices=["protoss", "terran", "zerg"], default="protoss")
    p.add_argument("--study", choices=["main", "generalization"], default="main")
    p.add_argument("--steps", type=int, default=405_000)
    p.add_argument("--seed", type=int, default=101)
    p.add_argument("--device", default="cpu")
    p.add_argument("--workers", type=int, default=None)
    p.add_argument("--eval-workers", type=int, default=2)
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--prepare-only", action="store_true")
    args = p.parse_args()
    if args.algorithm == "dmawm":
        run_dmawm(args)
    else:
        run_r3dm(args)


if __name__ == "__main__":
    main()
