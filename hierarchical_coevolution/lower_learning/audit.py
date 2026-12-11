"""Independent stdlib checks for finite-option lower-learning rollouts.

The sampler records every environment step and a trainable transition only
while the one permitted option is active.  This auditor recomputes shaping
from legal observations; it does not import the training or reward executor.
"""
from __future__ import annotations

from collections import Counter
import hashlib
import json
import math
from pathlib import Path
import argparse
import struct

from hierarchical_coevolution.audit import digest as manifest_digest, wilson, paired_difference_interval, binomial_tail


COMPONENTS = ("withdraw_distance_gain", "cover_target_attack_choice", "withdraw_health_loss")


class AuditError(ValueError):
    pass


def require(condition, message):
    if not condition:
        raise AuditError(message)


def read(path):
    with Path(path).open(encoding="utf-8") as stream:
        return json.load(stream)


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def canonical_sha(value):
    text = json.dumps(value, ensure_ascii=False, sort_keys=True, separators=(",", ":"), allow_nan=False)
    return hashlib.sha256(text.encode()).hexdigest()


def finite(value, message):
    require(type(value) in (int, float) and math.isfinite(value), message)
    return float(value)


def close(actual, expected, message, tolerance=1e-6):
    actual = finite(actual, message + ": nonfinite")
    require(math.isclose(actual, expected, rel_tol=tolerance, abs_tol=tolerance),
            message + f": recorded={actual} recomputed={expected}")


def bit(value, message):
    require(type(value) in (bool, int) and value in (0, 1), message)
    return int(value)


def number_vector(value, message, length=None):
    require(isinstance(value, list) and bool(value), message)
    if length is not None:
        require(len(value) == length, message + ": wrong length")
    for item in value:
        finite(item, message)
    return len(value)


def hp(unit):
    return (finite(unit["health"], "health") + finite(unit["shield"], "shield")) / max(
        1.0, finite(unit["max_health"], "max health") + finite(unit["max_shield"], "max shield"))


def numeric_id(name, prefix):
    require(isinstance(name, str) and name.startswith(prefix) and name[1:].isdigit(), "invalid entity id")
    return int(name[1:])


def reward_components(before, after, option, actions):
    """Recompute implemented geometric/action/health proxies independently."""
    b, a = before["state"], after["state"]
    protected, target = option["protected"], option["target"]
    ub, ua = b["allies"][protected], a["allies"][protected]
    distance = 0.0
    if target in b["visible_enemies"] and target in a["visible_enemies"] and ua["alive"]:
        old = math.dist(ub["position"], b["visible_enemies"][target]["position"])
        new = math.dist(ua["position"], a["visible_enemies"][target]["position"])
        distance = max(-1.0, min(1.0, (new - old) / 2.0))
    covers = [name for name, role in option["roles"].items() if role == "cover" and b["allies"][name]["alive"]]
    target_action = 6 + numeric_id(target, "e")
    count = sum(actions[numeric_id(name, "u")] == target_action and
                str(target_action) in before["questions"][name]["criteria"] for name in covers)
    return {"withdraw_distance_gain": distance,
            "cover_target_attack_choice": count / max(1, len(covers)),
            "withdraw_health_loss": max(-1.0, min(0.0, hp(ua) - hp(ub)))}


def validate_binding(option, payload, *, check_entry):
    require(isinstance(option, dict), "missing option state")
    protected, target, roles = option["protected"], option["target"], option["roles"]
    numeric_id(protected, "u")
    numeric_id(target, "e")
    require(type(option["elapsed"]) is int and 0 <= option["elapsed"] < 8, "option elapsed outside [0,7]")
    require(isinstance(roles, dict) and len(roles) >= 2, "invalid initial role assignments")
    require(roles.get(protected) == "withdraw", "protected unit has wrong role")
    require(all(role == ("withdraw" if name == protected else "cover") for name, role in roles.items()), "role assignment changed")
    state = payload["state"]
    require(state["allies"][protected]["alive"], "option executes after protected unit died")
    require(target in state["visible_enemies"], "option executes with unavailable target")
    living = [name for name, unit in state["allies"].items() if unit["alive"]]
    require(all(name in roles for name in living), "living unit missing from fixed controlled roles")
    if check_entry:
        require(len(living) >= 2 and set(roles) == set(living), "entry living participants mismatch")
        selected = min(living, key=lambda name: (hp(state["allies"][name]), numeric_id(name, "u")))
        require(protected == selected and hp(state["allies"][protected]) <= 0.8, "entry protected-unit binding mismatch")
        target_expected = min(state["visible_enemies"], key=lambda name: (
            math.dist(state["allies"][protected]["position"], state["visible_enemies"][name]["position"]), numeric_id(name, "e")))
        require(target == target_expected, "entry target binding mismatch")
        require(any(any(int(action) >= 6 for action in question["criteria"])
                    for question in payload["questions"].values()), "entry requires a legal attack")


def end_reason(option, after, true_terminal):
    if true_terminal:
        return "battle_terminal"
    state = after["state"]
    if not state["allies"].get(option["protected"], {}).get("alive", False):
        return "withdraw_dead"
    if option["target"] not in state["visible_enemies"]:
        return "target_unavailable"
    if option["elapsed"] + 1 >= 8:
        return "horizon"
    return None


def validate_rollout(path, task, *, expected_checkpoint_sha256=None,
                     expected_policy_version=None, expected_seed=None,
                     expected_arm=None, expected_env_steps=256,
                     expected_start_env_step=None, require_raw_terminal=False,
                     expected_n_enemies=None):
    """Validate one immutable on-policy batch without training or simulation.

    Old log-probabilities and values are checked for shape/range here; their
    numerical correspondence to the checkpoint is separately checked by the
    learner before any update. This function does not claim that verification.
    """
    path = Path(path).resolve()
    data = read(path)
    require(data.get("schema_version") == 1, "rollout schema mismatch")
    require(data.get("arm") in ("none", "guided"), "unknown training arm")
    for key, expected in (("checkpoint_sha256", expected_checkpoint_sha256), ("policy_version", expected_policy_version),
                          ("seed", expected_seed), ("arm", expected_arm)):
        if expected is not None:
            require(data[key] == expected, "unexpected " + key)
    require(type(data["policy_version"]) is int and data["policy_version"] >= 0, "invalid policy version")
    require(isinstance(data["checkpoint_sha256"], str) and bool(data["checkpoint_sha256"]), "missing checkpoint identity")
    require(task["contract_sha256"] == canonical_sha(task["shared_contract"]), "task contract hash mismatch")
    require(task["shared_contract"]["task_id"] == "withdraw_cover_8step_v1", "unsupported task")
    weights = task["SHAPING"]
    require(set(weights) == set(COMPONENTS), "reward template set mismatch")
    require(all(finite(weight, "invalid shaping weight") in (0, .01, .025, .05) for weight in weights.values()), "shaping weight outside frozen grid")
    require(sum(weights.values()) <= .1 + 1e-12, "shaping weight sum exceeds frozen bound")
    if data["arm"] == "none":
        require(all(weight == 0 for weight in weights.values()), "none arm has nonzero shaping weight")
    require(data["env_steps"] == expected_env_steps, "environment budget mismatch")
    collection = data["collection_steps"]
    require(isinstance(collection, list) and len(collection) == expected_env_steps, "collection log does not substantiate environment budget")
    start = collection[0]["env_step"] if expected_start_env_step is None else expected_start_env_step
    require(type(start) is int and start >= 1, "invalid collection start step")
    require([row["env_step"] for row in collection] == list(range(start, start + expected_env_steps)), "noncontiguous or duplicate environment steps")
    sampled = {}
    for row in collection:
        for flag in ("option_active", "true_terminal", "time_limit"):
            require(type(row[flag]) is bool, "collection flag must be boolean: " + flag)
        require(not (row["true_terminal"] and row["time_limit"]), "true terminal and time limit cannot both be true")
        require(isinstance(row["actions"], list) and row["actions"] and all(type(a) is int for a in row["actions"]), "invalid collection joint actions")
        if require_raw_terminal:
            check_terminal(row, len(row["actions"]), expected_n_enemies)
        if row["option_active"]:
            sampled[row["env_step"]] = row
    transitions = data["transitions"]
    require(isinstance(transitions, list), "transitions must be a list")
    require([row["env_step"] for row in transitions] == sorted(sampled), "trainable transitions do not match active collection steps")
    episode_options, bindings, option_steps, ended = {}, {}, Counter(), set()
    termination_counts = Counter()
    totals = Counter()
    obs_dim = critic_dim = n_agents = n_actions = None
    for index, row in enumerate(transitions):
        collection_row = sampled[row["env_step"]]
        require(row["episode_id"] == collection_row["episode_id"], "transition episode mismatch")
        require(row["actions"] == collection_row["actions"], "transition actions disagree with executed collection")
        for flag in ("true_terminal", "time_limit", "rollout_cut"):
            require(type(row[flag]) is bool, "transition flag must be boolean: " + flag)
        require(row["true_terminal"] == collection_row["true_terminal"] and row["time_limit"] == collection_row["time_limit"], "termination flag mismatch")
        before, after, option = row["before_payload"], row["after_payload"], row["option_before"]
        require(after["state"]["game_loop"] - before["state"]["game_loop"] == 8, "SC2 cadence differs from eight loops")
        require(after["state"]["steps_remaining"] == before["state"]["steps_remaining"] - 1, "remaining steps did not decrement once")
        if row["time_limit"]:
            require(after["state"]["steps_remaining"] == 0, "time limit before episode horizon")
        validate_binding(option, before, check_entry=option["elapsed"] == 0)
        key = (str(row["episode_id"]), str(row["option_id"]))
        require(key not in ended, "option executed again after termination")
        prior_option = episode_options.setdefault(str(row["episode_id"]), str(row["option_id"]))
        require(prior_option == str(row["option_id"]), "more than one option invocation in an episode")
        binding = {name: option[name] for name in ("protected", "target", "roles")}
        require(bindings.setdefault(key, binding) == binding, "role or target binding changed inside option")
        option_steps[key] += 1
        require(option_steps[key] <= 8, "more than eight control steps in one option")
        n = len(row["actions"])
        if n_agents is None:
            n_agents = n
        require(n == n_agents, "agent count changed")
        require(isinstance(row["obs"], list) and len(row["obs"]) == n, "actor observation count mismatch")
        require(isinstance(row["avail_actions"], list) and len(row["avail_actions"]) == n, "mask count mismatch")
        require(len(row["actor_active"]) == len(row["old_log_probs"]) == n, "actor vector count mismatch")
        for actor in range(n):
            name = f"u{actor}"
            obs_dim = number_vector(row["obs"][actor], "actor observation", obs_dim)
            mask = row["avail_actions"][actor]
            require(isinstance(mask, list) and bool(mask), "empty action mask")
            if n_actions is None:
                n_actions = len(mask)
            require(len(mask) == n_actions and all(type(v) in (bool, int) and v in (0, 1) for v in mask), "invalid action mask")
            require(any(mask), "no physically legal action")
            action = row["actions"][actor]
            require(type(action) is int and 0 <= action < n_actions and bool(mask[action]), "sampled unavailable action")
            alive = before["state"]["allies"][name]["alive"]
            require(type(row["actor_active"][actor]) is bool and row["actor_active"][actor] == bool(alive and name in option["roles"]),
                    "actor-active mask includes a dead/uncontrolled unit or excludes a controlled living one")
            question = before["questions"].get(name)
            allowed = {int(a) for a in question["criteria"]} if question else {0}
            require(allowed <= {a for a, valid in enumerate(mask) if valid}, "legal observation contains action outside physical mask")
            # build_request can remove native-mask-valid attacks/heals that SC2
            # rejects. Primitive exploration is deliberately bounded by SMAC's
            # native mask; selection is not proof that an attack caused damage.
            if not alive:
                require(action == 0 and allowed == {0}, "dead actor did not use no-op")
            require(finite(row["old_log_probs"][actor], "old log probability") <= 1e-6, "positive old log probability")
        require(any(row["actor_active"]), "option transition has no controlled living actor")
        critic_dim = number_vector(row["critic_obs"], "critic observation", critic_dim)
        number_vector(row["next_critic_obs"], "next critic observation", critic_dim)
        finite(row["old_value"], "old value")
        recomputed = reward_components(before, after, option, row["actions"])
        require(set(row["reward_components"]) == set(COMPONENTS), "recorded raw reward components missing")
        for name, value in recomputed.items():
            close(row["reward_components"][name], value, "raw reward component mismatch: " + name)
        aux = math.fsum(weights[name] * recomputed[name] for name in COMPONENTS)
        close(row["reward_aux"], aux, "auxiliary reward mismatch")
        close(row["reward"], finite(row["reward_env"], "environment reward") + aux, "training reward mismatch")
        if data["arm"] == "none":
            require(row["reward_aux"] == 0, "none auxiliary reward is not exactly zero")
        reason = end_reason(option, after, row["true_terminal"])
        require(row["option_end_reason"] == reason, "option termination reason mismatch")
        cut = row["env_step"] == start + expected_env_steps - 1
        require(row["rollout_cut"] == cut, "rollout cutoff flag mismatch")
        expected_bootstrap = 0 if reason is not None else 1
        expected_trace = int(reason is None and not row["time_limit"] and not cut)
        require(bit(row["bootstrap_mask"], "bootstrap flag") == expected_bootstrap, "incorrect finite-option bootstrap")
        require(bit(row["trace_mask"], "trace flag") == expected_trace, "incorrect GAE trace boundary")
        if expected_trace:
            require(index + 1 < len(transitions), "live GAE trace has no next transition")
            following = transitions[index + 1]
            require((str(following["episode_id"]), str(following["option_id"])) == key, "GAE trace crosses episode/option")
            require(following["env_step"] == row["env_step"] + 1 and following["option_before"]["elapsed"] == option["elapsed"] + 1,
                    "GAE trace skips a step")
            require(row["next_critic_obs"] == following["critic_obs"], "GAE next state differs from following state")
        else:
            termination_counts[reason or ("time_limit" if row["time_limit"] else "rollout_cut")] += 1
            ended.add(key)
        totals["active_actor_samples"] += sum(row["actor_active"])
        for name in ("reward_env", "reward_aux", "reward"):
            totals[name] += row[name]
    return {"schema_version": 1, "status": "complete", "path": str(path), "rollout_sha256": sha(path),
            "audit_source_sha256": sha(__file__), "seed": data["seed"], "arm": data["arm"],
            "policy_version": data["policy_version"], "checkpoint_sha256": data["checkpoint_sha256"],
            "contract_sha256": task["contract_sha256"], "shaping_weights": weights,
            "environment_steps": expected_env_steps, "start_env_step": start,
            "last_env_step": start + expected_env_steps - 1, "trainable_transitions": len(transitions),
            "active_actor_samples": totals["active_actor_samples"], "option_instances": len(bindings),
            "option_end_counts": dict(termination_counts), "reward_env_sum": totals["reward_env"],
            "reward_aux_sum": totals["reward_aux"], "training_reward_sum": totals["reward"],
            "dimensions": {"n_agents": n_agents, "n_actions": n_actions, "actor_obs": obs_dim, "critic_obs": critic_dim},
            "old_policy_numerical_replay_checked": False,
            "scope": "Finite-option rollout bookkeeping, legal masks and independently recomputed shaping; not a win-rate or convergence claim."}


def check_terminal(row, n_agents, n_enemies):
    require(type(row["terminated"]) is bool, "raw terminated flag missing")
    info = row["info"]
    for key, total in (("dead_allies", n_agents), ("dead_enemies", n_enemies)):
        require(type(info[key]) is int and 0 <= info[key] <= total, "invalid raw death count")
    require(type(info["battle_won"]) is bool, "raw battle_won must be boolean")
    terminal = bool(row["terminated"] and (info["battle_won"] or info["dead_allies"] == n_agents or info["dead_enemies"] == n_enemies))
    require(row["true_terminal"] == terminal, "true terminal differs from raw SMAC feedback")
    require(row["time_limit"] == (row["terminated"] and not terminal), "time limit differs from raw SMAC feedback")
    if row["time_limit"]:
        require(row["episode_steps"] >= row["episode_limit"], "raw time limit before episode horizon")


def check_conditioning(row, n_enemies):
    """Rebuild every added actor message and critic task field from public data.

    The native local-observation prefix is covered by the frozen source review,
    not reconstructed from the team summary (which is a different observation).
    """
    state, option = row["before_payload"]["state"], row["option_before"]
    n, actions = len(row["actions"]), len(row["avail_actions"][0])
    protected, target = state["allies"][option["protected"]], state["visible_enemies"][option["target"]]
    prot_ids = [float(option["protected"] == f"u{i}") for i in range(n)]
    target_ids = [float(option["target"] == f"e{i}") for i in range(n_enemies)]
    role_rows = []
    def f32(x):
        return struct.unpack("f", struct.pack("f", x))[0]
    for i in range(n):
        name = f"u{i}"
        unit, role = state["allies"][name], option["roles"].get(name)
        bits = [float(role == "withdraw"), float(role == "cover")]
        role_rows.extend(bits)
        own = [f32(x) for x in unit["position"]]
        prev = int(state["previous_action_ids"].get(name, 0))
        expected = bits + [(target["position"][j]-own[j])/32 for j in range(2)] + [hp(target), 1.]
        expected += [(protected["position"][j]-own[j])/32 for j in range(2)]
        expected += [hp(protected), min(1., max(0., (unit.get("weapon_cooldown_loops") or 0)/32)), (8-option["elapsed"])/8]
        expected += [float(prev == a) for a in range(actions)] + prot_ids + target_ids
        require(len(row["obs"][i]) > len(expected), "actor local observation prefix missing")
        for actual, value in zip(row["obs"][i][-len(expected):], expected):
            close(actual, f32(value), "actor public role/goal conditioning differs", tolerance=2e-6)
    task_fields = role_rows + prot_ids + target_ids
    for key, remaining in (("critic_obs", (8-option["elapsed"])/8), ("next_critic_obs", (7-option["elapsed"])/8)):
        expected = task_fields + [remaining]
        for actual, value in zip(row[key][-len(expected):], expected):
            close(actual, value, "critic option conditioning differs")


class ArtifactReader:
    def __init__(self):
        self.hashes = {}

    def record(self, path):
        path = Path(path).resolve()
        require(path.is_file(), "missing artifact: " + str(path))
        value = sha(path)
        require(str(path) not in self.hashes or self.hashes[str(path)] == value, "artifact changed during audit")
        self.hashes[str(path)] = value
        return value

    def json(self, path):
        self.record(path)
        return read(path)

    def jsonl(self, path):
        self.record(path)
        with Path(path).open(encoding="utf-8") as stream:
            return [json.loads(line) for line in stream if line.strip()]


def validate_manifest(data):
    require(data["version"] == 1 and manifest_digest({k:v for k,v in data.items() if k != "sha256"}) == data["sha256"], "manifest hash mismatch")
    episodes = data["episodes"]
    require(bool(episodes) and len({e["sha256"] for e in episodes}) == len(episodes), "duplicate scenario in manifest")
    require(len({e["sc2_seed"] for e in episodes}) == len(episodes), "duplicate SC2 seed in manifest")
    for row in episodes:
        require(manifest_digest(row["episode_config"]) == row["sha256"], "scenario content hash mismatch")


def sampling_audit(path, manifest, artifacts, *, expected_steps=None, evaluation=False):
    path = Path(path)
    require(artifacts.json(path/"manifest.json") == manifest, "sampling manifest differs from frozen manifest")
    episodes, summary, events = artifacts.json(path/"episodes.json"), artifacts.json(path/"summary.json"), artifacts.jsonl(path/"events.jsonl")
    require(summary["status"] == "complete" and summary["error"] is None, "sampling failed or incomplete")
    require(all(e["event"] in ("env_step","episode_started","episode_completed","episode_budget_truncated") for e in events), "unexpected sampling event")
    steps = [e for e in events if e["event"] == "env_step"]
    starts = [e for e in events if e["event"] == "episode_started"]
    ends = [e for e in events if e["event"] in ("episode_completed", "episode_budget_truncated")]
    require(len(starts) == len(ends) == len(episodes), "episode start/end event count differs")
    require(len(steps) == summary["env_steps"] == sum(e["steps"] for e in episodes), "sampling step budget mismatch")
    if expected_steps is not None:
        require(len(steps) == expected_steps, "wrong total environment budget")
    require([s["env_step"] for s in steps] == list(range(1, len(steps)+1)), "noncontiguous sampling event steps")
    config = manifest["env_args"]["capability_config"]
    n, enemies = config["n_units"], config["n_enemies"]
    for step in steps:
        require(len(step["actions"]) == n, "sampling action vector has wrong size")
        check_terminal(step, n, enemies)
    require(len(list((path/"replays").glob("*.SC2Replay"))) == len(episodes), "replay count mismatch")
    traces, initial = {}, {}
    for index, episode in enumerate(episodes, 1):
        require(episode["episode_id"] == index, "episode ids not consecutive")
        scenario = manifest["episodes"][index-1]
        require(episode["scenario_sha256"] == scenario["sha256"], "wrong scenario execution order")
        start, end = starts[index-1], ends[index-1]
        require(start["episode_id"] == end["episode_id"] == index, "episode event order mismatch")
        require(start["balance_audit"]["passed"] is True and start["balance_audit"]["mode"] == "native", "native unit balance audit failed")
        require(start["scenario_sha256"] == scenario["sha256"] and start["initial_state_sha256"] == episode["initial_state_sha256"], "initial state provenance mismatch")
        require({k:v for k,v in end.items() if k != "event"} == episode, "episode record differs from terminal event")
        rows = [s for s in steps if s["episode_id"] == index]
        require(len(rows) == episode["steps"] and [s["episode_steps"] for s in rows] == list(range(1,len(rows)+1)), "episode step accounting mismatch")
        require(not any(s["terminated"] for s in rows[:-1]), "episode continued after terminal")
        require(sum(s["option_active"] for s in rows) == episode["option_steps"] <= 8, "option invocation exceeds eight steps")
        active = [s["episode_steps"] for s in rows if s["option_active"]]
        require(not active or active == list(range(active[0],active[-1]+1)), "option invoked more than once in an episode")
        for j, s in enumerate([s for s in rows if s["option_active"]]):
            require(s["option_before"]["elapsed"] == j, "event option elapsed discontinuity")
        close(episode["reward"], sum(s["reward_env"] for s in rows), "episode environment return mismatch")
        if episode["complete"]:
            require(rows[-1]["terminated"] and episode["info"] == rows[-1]["info"], "complete episode lacks matching raw terminal")
            info = episode["info"]
            expected = "win" if info["battle_won"] else "draw" if info["dead_allies"] == n and info["dead_enemies"] == enemies else "timeout" if episode["steps"] >= rows[-1]["episode_limit"] and info["dead_allies"] < n else "loss"
            require(episode["outcome"] == expected, "outcome differs from raw SMAC result")
        else:
            require(not evaluation and index == len(episodes) and not rows[-1]["terminated"] and episode["outcome"] == "budget_truncated", "invalid partial episode")
        replay = Path(episode["replay"]).resolve()
        require(replay.parent == (path/"replays").resolve() and replay.stat().st_size > 0, "missing or unexpected replay")
        artifacts.record(replay)
        traces[scenario["sha256"]] = episode
        initial[scenario["sha256"]] = episode["initial_state_sha256"]
    complete = [e for e in episodes if e["complete"]]
    require(summary["completed_episodes"] == len(complete) and summary["partial_episodes"] == len(episodes)-len(complete), "summary episode count mismatch")
    require(summary["wins"] == sum(e["outcome"] == "win" for e in complete), "summary wins mismatch")
    require(summary["option_steps"] == sum(e["option_steps"] for e in episodes), "summary option steps mismatch")
    if evaluation:
        require(len(episodes) == len(manifest["episodes"]) and len(complete) == len(episodes), "evaluation must complete all frozen scenarios")
    return {"summary":summary, "episodes":episodes, "steps":steps, "traces":traces, "initial_states":initial}


def compare(reference, candidate):
    require(set(reference) == set(candidate), "paired scenarios differ")
    gains = sum(reference[k]["outcome"] != "win" and candidate[k]["outcome"] == "win" for k in reference)
    losses = sum(reference[k]["outcome"] == "win" and candidate[k]["outcome"] != "win" for k in reference)
    n, discordant = len(reference), gains+losses
    return {"games":n,"gains":gains,"losses":losses,"net_wins":gains-losses,"win_rate_difference":(gains-losses)/n,
            "paired_difference_95_conservative_interval":paired_difference_interval(gains,losses,n),
            "mcnemar_exact_two_sided_p": min(1.,2*binomial_tail(discordant,.5,0,min(gains,losses))) if discordant else 1.}


def audit_study(directory, *, training_only=False):
    """Full immutable artifact audit; never starts SC2, training or an LLM."""
    directory = Path(directory).resolve()
    repo = Path(__file__).resolve().parents[2]
    a = ArtifactReader()
    protocol_path = directory/"protocol.json"
    protocol, protocol_sha = a.json(protocol_path), a.record(protocol_path)
    require(protocol["training_seeds"] == [1701,1702,1703] and protocol["arms"] == ["none","guided"], "unexpected frozen matrix")
    require((protocol["batches"],protocol["batch_env_steps"],protocol["env_steps_per_arm_seed"],protocol["total_training_env_steps"],protocol["evaluation_scenarios"],protocol["total_evaluation_games"]) == (4,256,1024,6144,16,112), "frozen budget differs from audited pilot")
    for name, value in protocol["execution_source_hashes"].items():
        require(a.record(repo/name) == value, "frozen executable source changed: "+name)
        if name.endswith((".py",".txt")):
            require(a.record(directory/"source_snapshot"/name) == value, "frozen source snapshot differs: "+name)
    contract_source = (directory/"source_snapshot/hierarchical_coevolution/lower_learning/contract.py").read_text()
    require(contract_source.count("env.get_state()") == 2 and "rows.append(np.concatenate([np.asarray(env.get_obs_agent(i),dtype=np.float32), extra]))" in contract_source
            and "critic = np.concatenate([np.asarray(env.get_state(), dtype=np.float32), role_rows" in contract_source,
            "actor/critic observation source requires fresh independent review")
    manifests, used_scenarios, used_seeds = {}, set(), set()
    for name, spec in protocol["manifests"].items():
        data = a.json(directory/(name+".json")); validate_manifest(data)
        require(data["sha256"] == spec["sha256"] and len(data["episodes"]) == spec["count"], "manifest differs from protocol")
        hs, ss = {e["sha256"] for e in data["episodes"]}, {e["sc2_seed"] for e in data["episodes"]}
        require(not hs&used_scenarios and not ss&used_seeds, "new train/eval manifests overlap")
        used_scenarios |= hs; used_seeds |= ss; manifests[name] = data
    for name, value in a.json(directory/"historical_manifest_hashes.json").items():
        require(a.record(repo/name) == value, "historical manifest changed")
        data = a.json(repo/name); validate_manifest(data)
        require(not {e["sha256"] for e in data["episodes"]}&used_scenarios and not {e["sc2_seed"] for e in data["episodes"]}&used_seeds, "historical scenario or seed reused")
    task_freeze = a.json(directory/"task_freeze.json")
    require(task_freeze["protocol_sha256"] == protocol_sha, "task protocol freeze differs")
    tasks = {}
    for arm in ("none","guided","response"):
        path = directory/"tasks"/(arm+".json")
        require(a.record(path) == task_freeze[arm+"_sha256"], "task file changed")
        tasks[arm] = a.json(path)
    for arm in ("none","guided"):
        require(tasks[arm]["shared_contract"] == protocol["task_contract"] and tasks[arm]["contract_sha256"] == canonical_sha(protocol["task_contract"]), "arms have different task contract")
    require(all(v == 0 for v in tasks["none"]["SHAPING"].values()), "control shaping is not zero")
    require(tasks["guided"]["SHAPING"] == tasks["response"]["reward_weights"] and tasks["guided"]["response_sha256"] == canonical_sha(tasks["response"]), "compiled shaping differs from LLM response")
    require(tasks["response"]["fixed_task_contract"] == protocol["task_contract"], "LLM task echo changed roles/goal")
    llm_requests, llm_tokens, llm_results, selected_response_checked = 0, Counter(), [], False
    for path in sorted((directory/"llm").glob("attempt*/result.json")):
        meta = a.json(path); llm_results.append(meta)
        llm_requests += meta.get("provider_requests",0); llm_tokens.update(meta.get("usage",{}))
        for filename, key in (("input.json","input_sha256"),("schema.json","schema_sha256")):
            require(canonical_sha(a.json(path.parent/filename)) == meta[key], "LLM input/schema hash mismatch")
        require(a.record(path.parent/"prompt.txt") == meta["prompt_sha256"], "LLM prompt hash mismatch")
        a.record(path.parent/"request.json")
        if meta["status"] == "complete":
            response = a.json(path.parent/"response.json")
            require(canonical_sha(response) == meta["response_sha256"], "LLM response hash mismatch")
            if path.resolve() == Path(task_freeze["llm_result"]).resolve():
                require(response == tasks["response"], "selected task differs from actual LLM output")
                selected_response_checked = True
    require(1 <= llm_requests <= protocol["maximum_llm_requests"], "LLM request budget mismatch")
    require(any(m["status"] == "complete" for m in llm_results), "no completed model request")
    require(selected_response_checked, "selected model request not present and verified")
    initial_freeze = a.json(directory/"initialization_freeze.json")
    training, train_samples, paired_training_actions = {}, {}, []
    for seed in protocol["training_seeds"]:
        initial = directory/"initial"/str(seed)
        for name, value in initial_freeze[str(seed)].items():
            require(a.record(initial/name) == value, "shared initialization changed")
        init_policy, init_update = a.json(initial/"policy.json"), a.json(initial/"update.json")
        require(init_policy["checkpoint_sha256"] == a.record(initial/"checkpoint.pt") and init_policy["policy_version"] == 0 and init_update["status"] == "initialized" and not init_update["trained"], "invalid initialization")
        for arm in protocol["arms"]:
            label = f"{seed}/{arm}"; path = directory/"train"/label
            run, result = a.json(path/"run.json"), a.json(path/"result.json")
            manifest = manifests[f"train_manifest_{seed}"]
            require(run["seed"] == seed and run["arm"] == arm and run["protocol_sha256"] == protocol_sha and run["manifest_sha256"] == manifest["sha256"], "training run provenance mismatch")
            require(run["weights"] == tasks[arm]["SHAPING"] and run["task_sha256"] == task_freeze[arm+"_sha256"], "training shaping provenance mismatch")
            require(run["initial_checkpoint_sha256"] == init_policy["checkpoint_sha256"] and run["initial_policy_sha256"] == a.record(initial/"policy.json"), "training initialization mismatch")
            sample = sampling_audit(path/"sampling",manifest,a,expected_steps=1024)
            require(sample["summary"]["seed"] == seed and sample["summary"]["arm"] == arm, "sampling arm/seed mismatch")
            current, rollouts, updates, all_collection = initial, [], [], []
            for batch in range(4):
                b = path/f"batch_{batch}"; rollout_path = b/"rollout.json"
                policy = a.json(current/"policy.json")
                validation = validate_rollout(rollout_path,tasks[arm],expected_checkpoint_sha256=a.record(current/"checkpoint.pt"),
                    expected_policy_version=policy["policy_version"],expected_seed=seed,expected_arm=arm,
                    expected_start_env_step=1+256*batch,require_raw_terminal=True,expected_n_enemies=manifest["env_args"]["capability_config"]["n_enemies"])
                raw = a.json(rollout_path); all_collection.extend(raw["collection_steps"])
                for row in raw["transitions"]:
                    check_conditioning(row,manifest["env_args"]["capability_config"]["n_enemies"])
                    event = sample["steps"][row["env_step"]-1]
                    for key in ("option_before","option_end_reason","reward_env"):
                        require(event[key] == row[key], "transition differs from executed event: "+key)
                    require(event["policy_version"] == policy["policy_version"] and event["checkpoint_sha256"] == policy["checkpoint_sha256"], "event action policy identity differs")
                updated = b/"update"; metrics, new_policy = a.json(updated/"update.json"), a.json(updated/"policy.json")
                require(metrics["input_checkpoint_sha256"] == policy["checkpoint_sha256"] and metrics["input_policy_version"] == policy["policy_version"] and metrics["rollout_sha256"] == a.record(rollout_path), "update consumed wrong checkpoint/rollout")
                require(metrics["env_steps"] == 256 and metrics["option_transitions"] == validation["trainable_transitions"] and metrics["active_actor_samples"] == validation["active_actor_samples"], "update sample accounting mismatch")
                require(metrics["seed"] == seed and metrics["arm"] == arm, "update arm/seed mismatch")
                require(all(metrics["config"][k] == v for k,v in protocol["hyperparameters"].items()), "update hyperparameters changed")
                trained = validation["active_actor_samples"] > 0
                require(metrics["trained"] == trained and metrics["status"] == ("updated" if trained else "skipped"), "update status does not match available data")
                require(metrics["policy_version"] == policy["policy_version"]+int(trained) == new_policy["policy_version"], "policy version progression mismatch")
                require(metrics["checkpoint_sha256"] == new_policy["checkpoint_sha256"] == a.record(updated/"checkpoint.pt") and metrics["policy_json_sha256"] == a.record(updated/"policy.json"), "updated checkpoint/export hash mismatch")
                for network in ("actor","critic"):
                    require(metrics[network+"_parameter_sha256"] == new_policy[network+"_parameter_sha256"], "updated parameter hash mismatch")
                    expected_optimizer = 4*math.ceil((validation["active_actor_samples"] if network == "actor" else validation["trainable_transitions"])/128) if trained else 0
                    require(metrics[network+"_optimizer_steps"] == expected_optimizer, "optimizer step count mismatch")
                    if trained:
                        require(metrics[network+"_parameter_delta_l2"] > 0 and new_policy[network+"_parameter_sha256"] != policy[network+"_parameter_sha256"], "training did not change network parameters")
                    def flat(network_data):
                        return [x for layer in network_data["layers"] for row in layer["weight"]+[layer["bias"]] for x in row]
                    old_parameters,new_parameters = flat(policy[network]),flat(new_policy[network])
                    require(len(old_parameters) == len(new_parameters), "network shape changed during update")
                    delta = math.sqrt(math.fsum((x-y)**2 for x,y in zip(old_parameters,new_parameters)))
                    close(metrics[network+"_parameter_delta_l2"],delta,"parameter delta differs from independent JSON tensor recomputation")
                    validation.setdefault("independently_recomputed_parameter_delta_l2",{})[network] = delta
                if raw["transitions"]:
                    require(metrics["old_value_max_abs_error"] <= 1e-4 and metrics["old_log_prob_max_abs_error"] <= 1e-4, "old-policy numerical replay failed")
                rollouts.append(validation); updates.append(metrics); current = updated
            require(all({k:event[k] for k in collected} == collected for collected,event in zip(all_collection,sample["steps"])), "collection steps differ from raw execution events")
            require(result["status"] == "complete" and result["env_steps"] == 1024 and result["updates"] == updates, "training result incomplete or updates changed")
            require(Path(result["final_policy"]).resolve() == (current/"policy.json").resolve() and result["final_checkpoint_sha256"] == a.record(current/"checkpoint.pt") and result["final_policy_sha256"] == a.record(current/"policy.json"), "final checkpoint was not fixed last update")
            training[label] = {"summary":sample["summary"],"rollouts":rollouts,"updates":updates,"final_checkpoint_sha256":result["final_checkpoint_sha256"],"final_policy":result["final_policy"],"result_sha256":a.record(path/"result.json"),"final_policy_sha256":result["final_policy_sha256"]}
            train_samples[label] = sample
        left,right = train_samples[f"{seed}/none"]["initial_states"],train_samples[f"{seed}/guided"]["initial_states"]
        require(all(left[k] == right[k] for k in left.keys()&right.keys()), "training paired scene initial states differ")
        for batch in range(4):
            lbatch = a.json(directory/"train"/str(seed)/"none"/f"batch_{batch}"/"rollout.json")
            rbatch = a.json(directory/"train"/str(seed)/"guided"/f"batch_{batch}"/"rollout.json")
            paired_training_actions.append({"seed":seed,"batch":batch,
                "identical_collection":lbatch["collection_steps"] == rbatch["collection_steps"],
                "different_joint_actions":sum(l["actions"] != r["actions"] for l,r in zip(lbatch["collection_steps"],rbatch["collection_steps"]))})
        first_left = a.json(directory/"train"/str(seed)/"none/batch_0/rollout.json")
        first_right = a.json(directory/"train"/str(seed)/"guided/batch_0/rollout.json")
        require(first_left["collection_steps"] == first_right["collection_steps"], "first collection from shared initialization differs across arms")
        for lrow,rrow in zip(first_left["transitions"],first_right["transitions"]):
            require({k:v for k,v in lrow.items() if k not in ("reward","reward_aux")} == {k:v for k,v in rrow.items() if k not in ("reward","reward_aux")},
                    "first on-policy batch differs beyond auxiliary reward")
    extra_action_path = directory/"paired_training_action_diagnostic.json"
    if extra_action_path.exists():
        require(a.json(extra_action_path) == paired_training_actions, "training action diagnostic differs from independent recomputation")
    extra_delta_path = directory/"independent_parameter_delta_check.json"
    if extra_delta_path.exists():
        extra = a.json(extra_delta_path)
        require(len(extra) == 24 and len({(r["seed"],r["arm"],r["batch"]) for r in extra}) == 24, "independent parameter delta check incomplete")
        for row in extra:
            measured = training[f"{row['seed']}/{row['arm']}"]["rollouts"][row["batch"]]["independently_recomputed_parameter_delta_l2"]
            for network in ("actor","critic"):
                close(row[network+"_delta"],measured[network],"independent torch/export parameter delta differs")
    result = {"schema_version":1,"status":"training_complete" if training_only else "complete","study":str(directory),"protocol_sha256":protocol_sha,
              "training_environment_steps":sum(v["summary"]["env_steps"] for v in training.values()),"training":training,
              "llm":{"provider_requests":llm_requests,"usage":dict(llm_tokens),"selected_weights":tasks["guided"]["SHAPING"],"parameters_trained":False},
              "lower_parameter_training_runs":sum(any(u["trained"] for u in run["updates"]) for run in training.values()),
              "paired_training_action_diagnostic":paired_training_actions,
              "actor_information":{"frozen_source_reviewed":True,"broadcast_conditioning_recomputed":True,"native_local_observation_prefix_source":"env.get_obs_agent(i)","central_global_state_source":"critic only","scope":"All actor-added task messages derive from team-visible payload; local SMAC prefix source reviewed, not reconstructed from summary."},
              "scope":"Small finite-option PPO reward-guidance ablation; no convergence, new-skill admission or full coevolution claim."}
    diagnostic_path = directory/"final_policy_training_state_diagnostic.json"
    if diagnostic_path.exists():
        result["additional_posthoc_diagnostic"] = {"path":str(diagnostic_path),"sha256":a.record(diagnostic_path),
            "verification":"Artifact retained and hashed; final-policy greedy/TV diagnostics are not independently numerically recomputed by this auditor and are not evaluation outcomes."}
    if not training_only:
        freeze = a.json(directory/"training_freeze.json")
        evaluation, samples = {}, {}
        for label in ["rule"]+list(training):
            path = directory/"evaluation"/label
            run = a.json(path/"run.json")
            require(run["protocol_sha256"] == protocol_sha and run["manifest_sha256"] == manifests["eval_manifest"]["sha256"] and run["deterministic"] is True, "evaluation provenance mismatch")
            arm = label.split("/")[-1]
            require(run["arm"] == arm, "wrong evaluated arm")
            if label == "rule":
                require(run["checkpoint_sha256"] is None and run["policy_sha256"] is None and all(v == 0 for v in run["weights"].values()), "rule reference contains learned policy")
            else:
                tr = training[label]
                require(run["seed"] == int(label.split("/")[0]) and run["checkpoint_sha256"] == tr["final_checkpoint_sha256"] and run["policy_sha256"] == tr["final_policy_sha256"] and run["weights"] == tasks[arm]["SHAPING"], "evaluation policy/weights differ from frozen final")
                require(freeze[label] == {"result_sha256":tr["result_sha256"],"policy_sha256":tr["final_policy_sha256"],"checkpoint_sha256":tr["final_checkpoint_sha256"]}, "training freeze provenance differs")
            sample = sampling_audit(path/"sampling",manifests["eval_manifest"],a,evaluation=True)
            require(a.json(path/"result.json") == sample["summary"], "evaluation result summary differs")
            if label == "rule":
                require(sample["summary"]["option_steps"] == 0, "rule reference invoked learned option")
            for step in sample["steps"]:
                if step["option_active"]:
                    require(step["checkpoint_sha256"] == run["checkpoint_sha256"], "evaluation acted from different checkpoint")
            wins = sample["summary"]["wins"]
            evaluation[label] = {**sample["summary"],"games":16,"win_rate":wins/16,"wilson_95_interval":wilson(wins,16),"outcomes":{k:v["outcome"] for k,v in sample["traces"].items()}}
            samples[label] = sample
        for sample in samples.values():
            require(sample["initial_states"] == samples["rule"]["initial_states"], "evaluation initial states differ across arms/seeds")
        paired = {str(seed): compare(samples[f"{seed}/none"]["traces"],samples[f"{seed}/guided"]["traces"]) for seed in protocol["training_seeds"]}
        rule_comparisons = {label: compare(samples["rule"]["traces"],sample["traces"]) for label,sample in samples.items() if label != "rule"}
        result.update(evaluation=evaluation,paired_guided_minus_none=paired,secondary_minus_rule=rule_comparisons,
                      total_evaluation_games=112,unique_evaluation_scenarios=16,
                      mean_guided_minus_none=sum(p["win_rate_difference"] for p in paired.values())/3,
                      inference_warning="Three training seeds share the same sixteen evaluation scenarios. Do not treat the 48 per-arm games as 48 independent scenarios; rule reference is sixteen games, not forty-eight.")
    result["artifact_sha256"] = dict(sorted(a.hashes.items()))
    result["audit_source_sha256"] = sha(__file__)
    result["statistics_source_sha256"] = sha(repo/"hierarchical_coevolution/audit.py")
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--study",type=Path,required=True)
    parser.add_argument("--output",type=Path,required=True)
    parser.add_argument("--training-only",action="store_true")
    args = parser.parse_args()
    require(not args.output.exists(), "refusing to overwrite audit output")
    result = audit_study(args.study,training_only=args.training_only)
    args.output.parent.mkdir(parents=True,exist_ok=True)
    with args.output.open("x",encoding="utf-8") as stream:
        json.dump(result,stream,ensure_ascii=False,indent=2,allow_nan=False); stream.write("\n")
    print(json.dumps({k:result[k] for k in ("status","training_environment_steps")},ensure_ascii=False))


if __name__ == "__main__":
    main()
