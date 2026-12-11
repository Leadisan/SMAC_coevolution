"""Minimal CPU shared-actor CTDE PPO; independent of SC2 and not an official MAPPO reproduction.

The sampler supplies role/goal-conditioned actor vectors and centralized critic
vectors. Only controlled, living actors contribute to the policy objective.
One team critic and one team reward are used per recorded option transition.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
from pathlib import Path
import random

import numpy as np
import torch
from torch import nn
from torch.distributions import Categorical


ALGORITHM = "minimal_shared_actor_ctde_ppo"
MASK_LOGIT = -1e9
DEFAULTS = {
    "hidden_sizes": [64, 64], "epochs": 4, "minibatch_size": 128,
    "clip": 0.2, "gamma": 0.99, "gae_lambda": 0.95,
    "entropy_coef": 0.01, "value_loss_coef": 0.5,
    "learning_rate": 3e-4, "adam_eps": 1e-5, "max_grad_norm": 0.5,
    "old_prediction_tolerance": 1e-4, "cpu_threads": 1,
}


def require(condition, message):
    if not condition:
        raise ValueError(message)


def file_sha256(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def configure_cpu(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)


class MLP(nn.Module):
    def __init__(self, input_dim, output_dim, *, actor):
        super().__init__()
        self.layers = nn.ModuleList([
            nn.Linear(input_dim, 64), nn.Linear(64, 64), nn.Linear(64, output_dim),
        ])
        for index, layer in enumerate(self.layers):
            gain = (0.01 if actor else 1.0) if index == 2 else math.sqrt(2)
            nn.init.orthogonal_(layer.weight, gain=gain)
            nn.init.zeros_(layer.bias)

    def forward(self, x):
        for index, layer in enumerate(self.layers):
            x = layer(x)
            if index < len(self.layers) - 1:
                x = torch.tanh(x)
        return x


def masked_categorical(logits, available):
    require(logits.shape == available.shape, "logits/action-mask shape mismatch")
    available = available.bool()
    require(bool(available.any(dim=-1).all()), "active actor has no legal action")
    require(bool(torch.isfinite(logits).all()), "nonfinite logits")
    return Categorical(logits=logits.masked_fill(~available, MASK_LOGIT))


def compute_gae(rewards, values, next_values, bootstrap_masks, trace_masks,
                gamma=0.99, gae_lambda=0.95):
    arrays = [np.asarray(x, dtype=np.float64) for x in
              (rewards, values, next_values, bootstrap_masks, trace_masks)]
    rewards, values, next_values, bootstrap_masks, trace_masks = arrays
    require(all(x.ndim == 1 and x.shape == rewards.shape for x in arrays), "GAE shape mismatch")
    require(all(np.isfinite(x).all() for x in arrays), "nonfinite GAE input")
    require(np.isin(bootstrap_masks, [0, 1]).all() and np.isin(trace_masks, [0, 1]).all(), "nonbinary GAE mask")
    require(not len(trace_masks) or trace_masks[-1] == 0, "last batch transition must stop the trace")
    require(np.all(trace_masks <= bootstrap_masks), "trace cannot continue after a true terminal")
    advantages = np.zeros_like(rewards)
    carry = 0.0
    for t in range(len(rewards) - 1, -1, -1):
        delta = rewards[t] + gamma * bootstrap_masks[t] * next_values[t] - values[t]
        carry = delta + gamma * gae_lambda * trace_masks[t] * carry
        advantages[t] = carry
    return advantages.astype(np.float32), (advantages + values).astype(np.float32)


def clipped_value_loss(values, old_values, returns, clip=0.2):
    clipped = old_values + (values - old_values).clamp(-clip, clip)
    return 0.5 * torch.maximum((values - returns).square(), (clipped - returns).square()).mean()


def _config(seed, obs_dim, state_dim, n_actions):
    for name, value in (("seed", seed), ("obs_dim", obs_dim),
                        ("state_dim", state_dim), ("n_actions", n_actions)):
        require(type(value) is int and value >= (0 if name == "seed" else 1), "invalid " + name)
    return {**DEFAULTS, "seed": seed, "obs_dim": obs_dim,
            "state_dim": state_dim, "n_actions": n_actions}


def _models(config):
    actor = MLP(config["obs_dim"], config["n_actions"], actor=True)
    critic = MLP(config["state_dim"], 1, actor=False)
    kwargs = {"lr": config["learning_rate"], "eps": config["adam_eps"]}
    return actor, critic, torch.optim.Adam(actor.parameters(), **kwargs), torch.optim.Adam(critic.parameters(), **kwargs)


def _flat(model):
    return torch.cat([p.detach().reshape(-1).cpu() for p in model.parameters()])


def _parameter_sha(model):
    h = hashlib.sha256()
    for name, tensor in model.state_dict().items():
        h.update(name.encode("utf-8"))
        h.update(str(tuple(tensor.shape)).encode("ascii"))
        h.update(tensor.detach().cpu().contiguous().numpy().tobytes())
    return h.hexdigest()


def _network_export(model):
    return {
        "layers": [{"weight": layer.weight.detach().cpu().tolist(),
                    "bias": layer.bias.detach().cpu().tolist()} for layer in model.layers],
        "activations": ["tanh", "tanh", "identity"],
    }


def numpy_forward(network, observation):
    """Reference for the separate Python 3.10 sampler; float32 in and out."""
    result = np.asarray(observation, dtype=np.float32)
    for layer, activation in zip(network["layers"], network["activations"]):
        result = result @ np.asarray(layer["weight"], dtype=np.float32).T + np.asarray(layer["bias"], dtype=np.float32)
        if activation == "tanh":
            result = np.tanh(result)
        else:
            require(activation == "identity", "unsupported export activation")
    return result


def numpy_masked_log_probs(logits, available):
    logits = np.asarray(logits, dtype=np.float32)
    available = np.asarray(available, dtype=bool)
    require(logits.shape == available.shape and available.any(axis=-1).all(), "invalid NumPy action mask")
    logits = np.where(available, logits, np.float32(MASK_LOGIT))
    shifted = logits - np.max(logits, axis=-1, keepdims=True)
    return shifted - np.log(np.exp(shifted).sum(axis=-1, keepdims=True))


def _write_json(path, value):
    with Path(path).open("x", encoding="utf-8") as stream:
        json.dump(value, stream, ensure_ascii=False, indent=2, allow_nan=False)
        stream.write("\n")


def _save(output_dir, config, actor, critic, actor_optimizer, critic_optimizer,
          policy_version, arm, metrics):
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=False)
    checkpoint = {
        "schema_version": 1, "algorithm": ALGORITHM, "config": config,
        "policy_version": policy_version, "arm": arm,
        "actor": actor.state_dict(), "critic": critic.state_dict(),
        "actor_optimizer": actor_optimizer.state_dict(),
        "critic_optimizer": critic_optimizer.state_dict(),
    }
    checkpoint_path = output_dir / "checkpoint.pt"
    with checkpoint_path.open("xb") as stream:
        torch.save(checkpoint, stream)
    policy = {
        "schema_version": 1, "algorithm": ALGORITHM, "seed": config["seed"],
        "policy_version": policy_version, "checkpoint_sha256": file_sha256(checkpoint_path),
        "obs_dim": config["obs_dim"], "state_dim": config["state_dim"],
        "n_actions": config["n_actions"], "dtype": "float32", "mask_logit": MASK_LOGIT,
        "actor": _network_export(actor), "critic": _network_export(critic),
        "actor_parameter_sha256": _parameter_sha(actor),
        "critic_parameter_sha256": _parameter_sha(critic),
    }
    _write_json(output_dir / "policy.json", policy)
    metrics.update(policy_version=policy_version, checkpoint_sha256=policy["checkpoint_sha256"],
                   actor_parameter_sha256=policy["actor_parameter_sha256"],
                   critic_parameter_sha256=policy["critic_parameter_sha256"],
                   policy_json_sha256=file_sha256(output_dir / "policy.json"))
    _write_json(output_dir / "update.json", metrics)
    return metrics


def initialize(seed, obs_dim, state_dim, n_actions, output_dir):
    config = _config(seed, obs_dim, state_dim, n_actions)
    configure_cpu(seed)
    actor, critic, actor_optimizer, critic_optimizer = _models(config)
    return _save(output_dir, config, actor, critic, actor_optimizer, critic_optimizer, 0, None,
                 {"schema_version": 1, "operation": "init", "status": "initialized",
                  "algorithm": ALGORITHM, "config": config, "seed": seed,
                  "actor_optimizer_steps": 0, "critic_optimizer_steps": 0,
                  "actor_parameter_delta_l2": 0.0, "critic_parameter_delta_l2": 0.0,
                  "trained": False})


def _array(value, shape, name, dtype=np.float32):
    result = np.asarray(value)
    require(result.shape == shape, name + " shape mismatch")
    require(np.issubdtype(result.dtype, np.number) or result.dtype == np.bool_, name + " must be numeric")
    require(np.isfinite(result).all(), name + " contains nonfinite values")
    return result.astype(dtype)


def _validate_batch(batch, checkpoint, checkpoint_path):
    config = checkpoint["config"]
    require(type(batch.get("schema_version")) is int and batch["schema_version"] == 1, "invalid rollout schema")
    require(type(batch.get("seed")) is int and batch["seed"] == config["seed"], "rollout seed mismatch")
    require(type(batch.get("policy_version")) is int and batch["policy_version"] == checkpoint["policy_version"], "stale rollout policy version")
    require(batch.get("checkpoint_sha256") == file_sha256(checkpoint_path), "rollout checkpoint hash mismatch")
    require(batch.get("arm") in ("none", "guided"), "unknown training arm")
    require(checkpoint.get("arm") in (None, batch["arm"]), "cannot switch training arms")
    require(type(batch.get("env_steps")) is int and batch["env_steps"] > 0, "invalid total env_steps")
    rows = batch.get("transitions")
    require(isinstance(rows, list), "transitions must be a list")
    require(len(rows) <= batch["env_steps"], "more option transitions than environment steps")
    if not rows:
        return None
    first = np.asarray(rows[0]["obs"])
    require(first.ndim == 2 and first.shape[0] > 0, "invalid actor observation dimensions")
    n_agents = first.shape[0]
    data = {key: [] for key in ("obs", "avail_actions", "actions", "old_log_probs", "actor_active",
                                "critic_obs", "old_value", "reward_env", "reward_aux", "reward",
                                "next_critic_obs", "bootstrap_mask", "trace_mask")}
    for t, row in enumerate(rows):
        require(isinstance(row, dict), "transition must be an object")
        for key, shape in (("obs", (n_agents, config["obs_dim"])),
                           ("avail_actions", (n_agents, config["n_actions"])),
                           ("old_log_probs", (n_agents,)), ("actor_active", (n_agents,)),
                           ("critic_obs", (config["state_dim"],)),
                           ("next_critic_obs", (config["state_dim"],))):
            data[key].append(_array(row[key], shape, key))
        raw_actions = np.asarray(row["actions"])
        require(np.issubdtype(raw_actions.dtype, np.integer) and raw_actions.dtype != np.bool_, "actions must be integers")
        actions = _array(row["actions"], (n_agents,), "actions", dtype=np.int64)
        require(((actions >= 0) & (actions < config["n_actions"])).all(), "action outside discrete space")
        data["actions"].append(actions)
        available, active = data["avail_actions"][-1], data["actor_active"][-1]
        require(np.isin(available, [0, 1]).all() and np.isin(active, [0, 1]).all(), "nonbinary actor mask")
        for i in np.flatnonzero(active):
            require(bool(available[i].any()) and available[i, actions[i]] == 1, "active actor selected illegal action")
        for key in ("old_value", "reward_env", "reward_aux", "reward", "bootstrap_mask", "trace_mask"):
            value = row[key]
            require(type(value) in (int, float) and math.isfinite(value), "invalid scalar " + key)
            if key.endswith("mask"):
                require(value in (0, 1), "nonbinary transition mask")
            data[key].append(float(value))
        require(math.isclose(row["reward"], row["reward_env"] + row["reward_aux"], rel_tol=1e-6, abs_tol=1e-6), "reward decomposition mismatch")
        if batch["arm"] == "none":
            require(row["reward_aux"] == 0, "unguided arm has nonzero auxiliary reward")
        require(row["trace_mask"] <= row["bootstrap_mask"], "trace crosses true terminal")
        if row["trace_mask"]:
            require(t + 1 < len(rows), "last batch transition must stop the trace")
            require(np.allclose(row["next_critic_obs"], rows[t + 1]["critic_obs"], rtol=0, atol=1e-5), "trace crosses discontinuous centralized state")
    result = {key: np.asarray(value, dtype=np.int64 if key == "actions" else np.float32)
              for key, value in data.items()}
    return result


def _check_old_predictions(data, actor, critic, tolerance):
    active = data["actor_active"].astype(bool).reshape(-1)
    with torch.no_grad():
        values = critic(torch.from_numpy(data["critic_obs"])).squeeze(-1).numpy()
        value_error = float(np.max(np.abs(values - data["old_value"])))
        require(value_error <= tolerance, "old value mismatch; wrong critic or sampler")
        logp_error = 0.0
        if active.any():
            obs = torch.from_numpy(data["obs"].reshape(-1, data["obs"].shape[-1])[active])
            available = torch.from_numpy(data["avail_actions"].reshape(-1, data["avail_actions"].shape[-1])[active])
            actions = torch.from_numpy(data["actions"].reshape(-1)[active])
            expected = masked_categorical(actor(obs), available).log_prob(actions).numpy()
            recorded = data["old_log_probs"].reshape(-1)[active]
            logp_error = float(np.max(np.abs(expected - recorded)))
            require(logp_error <= tolerance, "old log-prob mismatch; off-policy or wrong mask")
        next_values = critic(torch.from_numpy(data["next_critic_obs"])).squeeze(-1).numpy()
    return next_values, {"old_value_max_abs_error": value_error, "old_log_prob_max_abs_error": logp_error}


def update(checkpoint_path, rollout_path, output_dir):
    checkpoint_path, rollout_path = Path(checkpoint_path), Path(rollout_path)
    checkpoint = torch.load(checkpoint_path, map_location="cpu", weights_only=True)
    require(checkpoint.get("schema_version") == 1 and checkpoint.get("algorithm") == ALGORITHM, "unsupported checkpoint")
    config = checkpoint["config"]
    require(config == _config(config["seed"], config["obs_dim"], config["state_dim"], config["n_actions"]), "checkpoint hyperparameters differ from frozen implementation")
    configure_cpu(config["seed"] + checkpoint["policy_version"])
    actor, critic, actor_optimizer, critic_optimizer = _models(config)
    actor.load_state_dict(checkpoint["actor"])
    critic.load_state_dict(checkpoint["critic"])
    actor_optimizer.load_state_dict(checkpoint["actor_optimizer"])
    critic_optimizer.load_state_dict(checkpoint["critic_optimizer"])
    batch = json.loads(rollout_path.read_text(encoding="utf-8"))
    data = _validate_batch(batch, checkpoint, checkpoint_path)
    metrics = {
        "schema_version": 1, "operation": "update", "algorithm": ALGORITHM,
        "seed": config["seed"], "arm": batch["arm"], "config": config,
        "input_policy_version": checkpoint["policy_version"],
        "input_checkpoint_sha256": file_sha256(checkpoint_path),
        "rollout_sha256": file_sha256(rollout_path), "env_steps": batch["env_steps"],
        "option_transitions": len(batch["transitions"]),
        "actor_optimizer_steps": 0, "critic_optimizer_steps": 0,
        "actor_parameter_delta_l2": 0.0, "critic_parameter_delta_l2": 0.0,
        "trained": False,
    }
    before_actor, before_critic = _flat(actor), _flat(critic)
    active_count = int(data["actor_active"].sum()) if data is not None else 0
    metrics["active_actor_samples"] = active_count
    next_values = None
    if data is not None:
        next_values, errors = _check_old_predictions(data, actor, critic, config["old_prediction_tolerance"])
        metrics.update(errors)
    if not active_count:
        metrics.update(status="skipped", reason="no_option_transitions" if data is None else "no_active_actor_samples")
        return _save(output_dir, config, actor, critic, actor_optimizer, critic_optimizer,
                     checkpoint["policy_version"], batch["arm"], metrics)

    advantages, returns = compute_gae(data["reward"], data["old_value"], next_values,
                                      data["bootstrap_mask"], data["trace_mask"],
                                      config["gamma"], config["gae_lambda"])
    active = data["actor_active"].astype(bool).reshape(-1)
    obs = torch.from_numpy(data["obs"].reshape(-1, config["obs_dim"])[active])
    available = torch.from_numpy(data["avail_actions"].reshape(-1, config["n_actions"])[active])
    actions = torch.from_numpy(data["actions"].reshape(-1)[active])
    old_logp = torch.from_numpy(data["old_log_probs"].reshape(-1)[active])
    expanded_advantages = np.repeat(advantages, data["actor_active"].shape[1])[active]
    actor_advantages = torch.from_numpy((expanded_advantages - expanded_advantages.mean()) /
                                       (expanded_advantages.std() + 1e-8))
    states = torch.from_numpy(data["critic_obs"])
    old_values = torch.from_numpy(data["old_value"])
    target_returns = torch.from_numpy(returns)
    actor_stats, critic_stats = [], []
    rng = np.random.default_rng(config["seed"] + 1000003 * (checkpoint["policy_version"] + 1))
    for _epoch in range(config["epochs"]):
        order = rng.permutation(active_count)
        for start in range(0, active_count, config["minibatch_size"]):
            idx = torch.from_numpy(order[start:start + config["minibatch_size"]])
            dist = masked_categorical(actor(obs[idx]), available[idx])
            log_ratio = dist.log_prob(actions[idx]) - old_logp[idx]
            ratio = log_ratio.exp()
            surrogate = torch.minimum(ratio * actor_advantages[idx],
                                      ratio.clamp(1 - config["clip"], 1 + config["clip"]) * actor_advantages[idx])
            policy_loss = -surrogate.mean()
            entropy = dist.entropy().mean()
            loss = policy_loss - config["entropy_coef"] * entropy
            require(bool(torch.isfinite(loss)), "nonfinite policy loss")
            actor_optimizer.zero_grad(set_to_none=True)
            loss.backward()
            grad_norm = nn.utils.clip_grad_norm_(actor.parameters(), config["max_grad_norm"], error_if_nonfinite=True)
            actor_optimizer.step()
            metrics["actor_optimizer_steps"] += 1
            actor_stats.append({"samples": len(idx), "policy_loss": float(policy_loss.detach()),
                                "entropy": float(entropy.detach()), "grad_norm": float(grad_norm),
                                "approx_kl": float(((ratio - 1) - log_ratio).mean().detach()),
                                "clip_fraction": float(((ratio - 1).abs() > config["clip"]).float().mean().detach())})
        order = rng.permutation(len(states))
        for start in range(0, len(states), config["minibatch_size"]):
            idx = torch.from_numpy(order[start:start + config["minibatch_size"]])
            value_loss = clipped_value_loss(critic(states[idx]).squeeze(-1), old_values[idx], target_returns[idx], config["clip"])
            require(bool(torch.isfinite(value_loss)), "nonfinite value loss")
            critic_optimizer.zero_grad(set_to_none=True)
            (config["value_loss_coef"] * value_loss).backward()
            grad_norm = nn.utils.clip_grad_norm_(critic.parameters(), config["max_grad_norm"], error_if_nonfinite=True)
            critic_optimizer.step()
            metrics["critic_optimizer_steps"] += 1
            critic_stats.append({"samples": len(idx), "value_loss": float(value_loss.detach()), "grad_norm": float(grad_norm)})

    def means(rows):
        total = sum(row["samples"] for row in rows)
        return {key: sum(row[key] * row["samples"] for row in rows) / total
                for key in rows[0] if key != "samples"}

    metrics.update(status="updated", trained=True,
                   actor_parameter_delta_l2=float(torch.linalg.vector_norm(_flat(actor) - before_actor)),
                   critic_parameter_delta_l2=float(torch.linalg.vector_norm(_flat(critic) - before_critic)),
                   actor_statistics=means(actor_stats), critic_statistics=means(critic_stats),
                   reward_env_sum=float(data["reward_env"].sum()),
                   reward_aux_sum=float(data["reward_aux"].sum()),
                   advantage_mean=float(advantages.mean()), advantage_std=float(advantages.std()),
                   return_mean=float(returns.mean()),
                   bootstrap_transition_count=int(data["bootstrap_mask"].sum()),
                   trace_continuation_count=int(data["trace_mask"].sum()))
    require(bool(torch.isfinite(_flat(actor)).all() and torch.isfinite(_flat(critic)).all()), "nonfinite updated parameters")
    return _save(output_dir, config, actor, critic, actor_optimizer, critic_optimizer,
                 checkpoint["policy_version"] + 1, batch["arm"], metrics)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)
    init = sub.add_parser("init")
    for name in ("seed", "obs-dim", "state-dim", "n-actions"):
        init.add_argument("--" + name, type=int, required=True)
    init.add_argument("--output-dir", type=Path, required=True)
    train = sub.add_parser("update")
    train.add_argument("--checkpoint", type=Path, required=True)
    train.add_argument("--rollout", type=Path, required=True)
    train.add_argument("--output-dir", type=Path, required=True)
    args = parser.parse_args()
    if args.command == "init":
        result = initialize(args.seed, args.obs_dim, args.state_dim, args.n_actions, args.output_dir)
    else:
        result = update(args.checkpoint, args.rollout, args.output_dir)
    print(json.dumps({k: result[k] for k in ("status", "policy_version", "trained", "actor_parameter_delta_l2", "critic_parameter_delta_l2")}, allow_nan=False))


if __name__ == "__main__":
    main()
