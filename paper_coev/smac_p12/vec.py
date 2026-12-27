from __future__ import annotations

import importlib.util
import os
import subprocess
import sys
from typing import List

from paper_coev.vec_env import CONDA_PYTHON, SubprocSMACVecEnv, _FdPipeConn, _set_pdeathsig


class StrictVec(SubprocSMACVecEnv):
    """Vectorized persistent warm-reset Two-Wave SMACv2 environment pool."""

    def __init__(self, n_envs: int, race: str = "protoss", regime: str = "in_dist", n_units: int = 5, base_seed: int = 1000):
        self.n_envs = int(n_envs)
        self.race = race
        self.regime = regime
        self.n_units = int(n_units)
        self.base_seed = int(base_seed)
        self.parents: List[_FdPipeConn] = []
        self.procs: List[subprocess.Popen] = []

        worker_env = os.environ.copy()
        worker_env["PYTHONDONTWRITEBYTECODE"] = "1"
        worker_env["TMPDIR"] = "/home/ubuntu/yunpan/RSI-STAR/paper_coev/.tmp"
        worker_env["SC2PATH"] = "/home/ubuntu/yunpan/RSI-STAR/StarCraftII"
        worker_env["PYTHONPATH"] = "/home/ubuntu/yunpan/RSI-STAR/baselines/repos/smacv2:/home/ubuntu/yunpan/RSI-STAR"
        worker_env.pop("PROTOCOL_BUFFERS_PYTHON_IMPLEMENTATION", None)
        for k in ("http_proxy", "https_proxy", "HTTP_PROXY", "HTTPS_PROXY", "all_proxy", "ALL_PROXY"):
            worker_env.pop(k, None)

        if importlib.util.find_spec("pysc2") is not None:
            py_exe = sys.executable
        else:
            py_exe = str(CONDA_PYTHON) if CONDA_PYTHON.exists() else sys.executable
        for i in range(self.n_envs):
            p2c_r, p2c_w = os.pipe()
            c2p_r, c2p_w = os.pipe()
            cmd = [
                py_exe,
                "-u",
                "-m",
                "paper_coev.smac_p12.twowave_worker",
                str(p2c_r),
                str(c2p_w),
                str(i),
                str(race),
                str(regime),
                str(n_units),
                str(base_seed + i),
            ]
            proc = subprocess.Popen(
                cmd,
                stdin=subprocess.DEVNULL,
                stdout=subprocess.DEVNULL,
                stderr=subprocess.DEVNULL,
                pass_fds=(p2c_r, c2p_w),
                preexec_fn=_set_pdeathsig,
                env=worker_env,
            )
            os.close(p2c_r)
            os.close(c2p_w)
            self.parents.append(_FdPipeConn(c2p_r, p2c_w))
            self.procs.append(proc)

        self.parents[0].send(("env_info", None))
        self.env_info = self.parents[0].recv()
        self.n_agents = int(self.env_info["n_agents"])
        self.n_actions = int(self.env_info["n_actions"])
        self.obs_shape = int(self.env_info["obs_shape"])
        self.state_shape = int(self.env_info["state_shape"])
        self.episode_limit = int(self.env_info["episode_limit"])
        self._closed = False
