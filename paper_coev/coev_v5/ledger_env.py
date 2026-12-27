"""Count native SMAC actions inside private workers. No change to the frozen evaluator.

A journal entry is started immediately before a native call and committed only when
SMAC's own counter advances by one. An interrupted call invalidates the run.
"""

from __future__ import annotations

import os
import subprocess
import sys
from collections import Counter
from contextlib import contextmanager
from pathlib import Path

import numpy as np

from paper_coev.config import ROOT, SMACV2_ROOT, TMP_ROOT
from paper_coev.vec_env import SubprocSMACVecEnv, _FdPipeConn

COLUMNS = ("demo", "skill_train", "pre_option", "combat", "dev_eval", "test_eval")
RALLY_MODES = ("clipped_west", "team_centroid")
HANDOVERS = ("reset", "shadow")


def rally_goal(xy, mode):
    if mode == "team_centroid":
        return np.mean(xy, axis=0)
    if mode == "clipped_west":
        from paper_coev.coev_options.options import rally_goal_from_xy

        return rally_goal_from_xy(xy)
    raise ValueError("unknown rally mode")


def regroup_task(obs, rally_mode="clipped_west", **kwargs):
    """One constructor for option training and deployment, including initial deficit."""
    from paper_coev.coev_options.options import RegroupTask, extract_ally_xy_vit

    task = RegroupTask(obs, **kwargs)
    task.goal = rally_goal(extract_ally_xy_vit(obs, task.race)[0], rally_mode)
    task.previous = task.measure(obs)
    task.initial = dict(task.previous)
    return task


def handover(hidden, last_action, mode="reset"):
    """V4.1 training starts the successor with both tensors empty. Shadow is a probe."""
    if mode == "reset":
        hidden.zero_()
        last_action.zero_()
    elif mode != "shadow":
        raise ValueError("unknown GRU mode")
    return hidden, last_action


def aligned_combat_env(vec, **kwargs):
    """V4.1-compatible training adapter. Account for prefixes nested within auto-reset.

    Training still initializes both GRU and last action to zero in train_v41_ppo.
    This adapter is not invoked by P0/P1, which only use dev_eval.
    """
    from paper_coev.coev_v41.skills_v41 import V41CombatEnv

    class CountedCombatEnv(V41CombatEnv):
        def _advance_opening_regroup(self, *args):
            with self.vec.column("pre_option"):
                return super()._advance_opening_regroup(*args)

        def step_auto(self, actions):
            with self.vec.column("combat"):
                return super().step_auto(actions)

    return CountedCombatEnv(vec, **kwargs)


class NativeJournal:
    def __init__(self, stream):
        self.stream = stream
        self.phase = None

    def call(self, step, env, actions):
        phase, self.phase = self.phase, None
        if phase not in COLUMNS:
            raise RuntimeError("native step with no assigned ledger column")
        before = env._total_steps
        self.stream.write(phase + " ")
        self.stream.flush()
        result = step(env, actions)
        if env._total_steps != before + 1:
            # Native protocol failures can return (0, True, {}) after a reconnect.
            raise RuntimeError("SMAC did not complete exactly one environment step")
        self.stream.write("ok\n")
        self.stream.flush()
        return result


def read_journal(path):
    counts = Counter()
    with Path(path).open(encoding="ascii") as f:
        for line in f:
            column, _, receipt = line.partition(" ")
            if column not in COLUMNS or receipt != "ok\n":
                raise RuntimeError(f"unfinished or invalid native step in {path}")
            counts[column] += 1
    return counts


def _worker():
    # Partition SC2 websocket ports deterministically per worker so concurrent strict restarts
    # can never collide on the same ephemeral port.
    try:
        import portpicker

        wid = int(sys.argv[3])
        lo, hi = 25000 + wid * 250, 25000 + (wid + 1) * 250
        cursor = [lo]

        def _disjoint_port():
            for _ in range(hi - lo):
                port = cursor[0]
                cursor[0] = lo + ((port - lo + 1) % (hi - lo))
                if portpicker.is_port_free(port):
                    return port
            return portpicker._pick_unused_port_without_server()

        portpicker.pick_unused_port = _disjoint_port
    except Exception:
        pass
    # Only this private interpreter imports StarCraft2Env. Reuse the early-reset
    # fix and strict seeded create/join protocol, including initial-state hashes.
    from paper_coev.diagnostics.skill_worker_20261210 import StarCraft2Env, worker

    recv = worker._recv_obj
    raw_step = StarCraft2Env.step
    with open(sys.argv[8], "x", encoding="ascii") as f:
        journal = NativeJournal(f)

        def receive(fd):
            cmd, body = recv(fd)
            if cmd in ("step", "step_auto"):
                journal.phase, body = body
            return cmd, body

        def counted_step(env, actions):
            return journal.call(raw_step, env, actions)

        worker._recv_obj = receive
        StarCraft2Env.step = counted_step
        worker.main()


class _Channel:
    """Tag even direct parents[i].send calls, and deliver the last observation."""

    def __init__(self, raw, owner, index):
        self.raw, self.owner, self.index = raw, owner, index
        self.pending = None
        self.receipts = Counter()

    def send(self, obj):
        cmd, payload = obj
        if cmd in ("step", "step_auto"):
            if self.pending or self.owner.phase not in COLUMNS:
                raise RuntimeError("overlapping or unclassified worker action")
            self.pending = (cmd, self.owner.phase)
            payload = (self.owner.phase, payload)
        self.raw.send((cmd, payload))

    def recv(self):
        data = self.raw.recv()
        if self.pending:
            cmd, phase = self.pending
            self.pending = None
            self.receipts[phase] += 1
            if cmd == "step" and data[4] and self.owner.runner is not None:
                self.owner.runner.on_terminal(self.index, data[0], data[2])
        return data

    def close(self):
        self.raw.close()


class LedgerEnv(SubprocSMACVecEnv):
    """Use one journal per process and reconcile against parent acknowledgements."""

    def __init__(self, n_envs, directory, base_seed):
        if n_envs < 1:
            raise ValueError("n_envs must be positive")
        self.n_envs, self.race, self.n_units = n_envs, "protoss", 5
        self.regime, self.base_seed = "in_dist", base_seed
        self.directory = Path(directory)
        self.directory.mkdir(parents=True, exist_ok=False)
        self._closed = False
        self.phase = self.runner = None
        self.procs, self.parents, self.logs = [], [], []
        env = os.environ.copy()
        env.update(
            PYTHONDONTWRITEBYTECODE="1",
            TMPDIR=str(TMP_ROOT),
            SC2PATH=str(ROOT / "StarCraftII"),
            CUDA_VISIBLE_DEVICES="",
            PYTHONPATH=f"{SMACV2_ROOT}:{ROOT}",
            OMP_NUM_THREADS="1",
            MKL_NUM_THREADS="1",
            OPENBLAS_NUM_THREADS="1",
        )
        for key in list(env):
            if (
                key.lower() in ("http_proxy", "https_proxy", "all_proxy")
                or key == "PROTOCOL_BUFFERS_PYTHON_IMPLEMENTATION"
            ):
                del env[key]
        TMP_ROOT.mkdir(parents=True, exist_ok=True)
        try:
            for i in range(n_envs):
                self._start(i, env)
            for conn in self.parents:
                conn.send(("env_info", None))
            infos = [c.recv() for c in self.parents]
            for key in ("n_agents", "n_actions", "obs_shape", "state_shape", "episode_limit"):
                if len({int(info[key]) for info in infos}) != 1:
                    raise RuntimeError("worker dimensions disagree")
                setattr(self, key, int(infos[0][key]))
            if (self.n_agents, self.n_actions) != (5, 11):
                raise RuntimeError("unexpected V4.1 environment")
        except BaseException:
            self.close()
            raise

    def _start(self, i, env):
        path = self.directory / f"worker_{i}.steps"
        self.logs.append(path)
        read1, write1 = os.pipe()
        read2, write2 = os.pipe()
        cmd = [
            sys.executable,
            "-B",
            "-u",
            "-m",
            "paper_coev.coev_v5.ledger_env",
            str(read1),
            str(write2),
            str(i),
            self.race,
            self.regime,
            str(self.n_units),
            str(self.base_seed + i),
            str(path.resolve()),
        ]
        try:
            with path.with_suffix(".stderr").open("xb") as log:
                p = subprocess.Popen(
                    cmd,
                    cwd=ROOT,
                    env=env,
                    pass_fds=(read1, write2),
                    stdout=subprocess.DEVNULL,
                    stderr=log,
                )
        except BaseException:
            os.close(read2)
            os.close(write1)
            raise
        finally:
            os.close(read1)
            os.close(write2)
        self.procs.append(p)
        self.parents.append(_Channel(_FdPipeConn(read2, write1), self, i))

    @contextmanager
    def column(self, name):
        if name not in COLUMNS:
            raise ValueError(name)
        old, self.phase = self.phase, name
        try:
            yield
        finally:
            self.phase = old

    def evaluate_panel(self, panel, policy_runner, *, column="dev_eval"):
        if column not in ("dev_eval", "test_eval"):
            raise ValueError(column)
        before = self.counts()
        self.runner = policy_runner
        try:
            with self.column(column):
                result = super().evaluate_panel(
                    panel, policy_runner, deterministic=True, strict_restart=True
                )
        finally:
            self.runner = None
        delta = self.counts()
        for key in COLUMNS:
            delta[key] -= before[key]
            expected = sum(ep["ep_len"] for ep in result["episodes"]) if key == column else 0
            if delta[key] != expected:
                raise RuntimeError(f"episode/native ledger mismatch: {key}")
        result["steps"] = delta
        return result

    def counts(self):
        counts = dict.fromkeys(COLUMNS, 0)
        for channel, path in zip(self.parents, self.logs, strict=True):
            native = read_journal(path)
            if channel.pending or native != channel.receipts:
                raise RuntimeError(f"worker/parent mismatch: {path}")
            for k in COLUMNS:
                counts[k] += native[k]
        return counts


if __name__ == "__main__":
    _worker()
