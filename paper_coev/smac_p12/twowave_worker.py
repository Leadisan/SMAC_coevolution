"""Persistent warm-reset worker for SMACv2 P12 TwoWaveObs."""
from __future__ import annotations

import ctypes
import os
import pickle
import signal
import struct
import sys

ROOT = "/home/ubuntu/yunpan/RSI-STAR"
SMACV2_ROOT = "/home/ubuntu/yunpan/RSI-STAR/baselines/repos/smacv2"
for p in (SMACV2_ROOT, ROOT):
    if p not in sys.path:
        sys.path.insert(0, p)

os.environ["PYTHONDONTWRITEBYTECODE"] = "1"
os.environ["TMPDIR"] = "/home/ubuntu/yunpan/RSI-STAR/paper_coev/.tmp"
os.environ["SC2PATH"] = "/home/ubuntu/yunpan/RSI-STAR/StarCraftII"
for k in ("http_proxy", "https_proxy", "HTTP_PROXY", "HTTPS_PROXY", "all_proxy", "ALL_PROXY"):
    os.environ.pop(k, None)

import numpy as np
from paper_coev.config import SMAC_MAP_DIR, build_official_smacv2_kwargs
from paper_coev.vec_env import SMACv2EpisodeFactory, spec_to_reset_config


def _set_pdeathsig() -> None:
    try:
        libc = ctypes.CDLL("libc.so.6")
        libc.prctl(1, signal.SIGTERM)
    except Exception:
        pass


def _read_exact(fd: int, n: int) -> bytes:
    chunks = []
    rem = n
    while rem > 0:
        b = os.read(fd, rem)
        if not b:
            raise EOFError("IPC pipe closed")
        chunks.append(b)
        rem -= len(b)
    return b"".join(chunks)


def _recv_obj(r_fd: int):
    hdr = _read_exact(r_fd, 4)
    (size,) = struct.unpack("!I", hdr)
    return pickle.loads(_read_exact(r_fd, size))


def _send_obj(w_fd: int, obj) -> None:
    data = pickle.dumps(obj, protocol=pickle.HIGHEST_PROTOCOL)
    hdr = struct.pack("!I", len(data))
    mv = memoryview(hdr + data)
    written = 0
    while written < len(mv):
        written += os.write(w_fd, mv[written:])


def main() -> None:
    _set_pdeathsig()
    r_fd = int(sys.argv[1])
    w_fd = int(sys.argv[2])
    worker_id = int(sys.argv[3])
    race = sys.argv[4]
    regime = sys.argv[5]
    n_units = int(sys.argv[6])
    seed = int(sys.argv[7])

    import random
    from pysc2 import maps as pysc2_maps
    from s2clientprotocol import sc2api_pb2 as sc_pb
    from smacv2.env.starcraft2.maps import smac_maps
    from smacv2.env.starcraft2.starcraft2 import CannotResetException, difficulties, races
    from paper_coev.smac_p12.twowave_env import TwoWaveObs

    smac_maps.SMACMap.directory = str(SMAC_MAP_DIR)
    env_kwargs = build_official_smacv2_kwargs(race=race, regime=regime, n_units=n_units, seed=seed)
    env = TwoWaveObs(**env_kwargs)
    factory = SMACv2EpisodeFactory(race=race, regime=regime, n_units=n_units, seed=seed + 10007 * (worker_id + 1))

    warm_restart = env._restart

    def _recreate_seeded_game():
        _map = pysc2_maps.get(env.map_name)
        create = sc_pb.RequestCreateGame(
            local_map=sc_pb.LocalMap(
                map_path=_map.path,
                map_data=env._run_config.map_data(_map.path),
            ),
            realtime=False,
            random_seed=env._seed,
        )
        create.player_setup.add(type=sc_pb.Participant)
        create.player_setup.add(
            type=sc_pb.Computer,
            race=races[env._bot_race],
            difficulty=difficulties[env.difficulty],
        )
        env._controller.create_game(create)
        env._controller.join_game(env.game)

    def _do_reset(spec=None, strict_restart: bool = False):
        env._restart = _recreate_seeded_game if strict_restart else warm_restart
        for _ in range(8):
            cur_spec = spec if spec is not None else factory.next_spec()
            rcfg = spec_to_reset_config(cur_spec)
            if "wave2" in cur_spec:
                rcfg["wave2"] = dict(cur_spec["wave2"])
            if strict_restart:
                ep_seed = int(cur_spec.get("seed", 0)) % (2**31 - 1)
                env._seed = ep_seed
                random.seed(ep_seed)
                np.random.seed(ep_seed)
            try:
                env.reset(rcfg)
                obs = np.asarray(env.get_obs(), dtype=np.float32)
                state = np.asarray(env.get_state(), dtype=np.float32)
                avail = np.asarray(env.get_avail_actions(), dtype=np.float32)
                from paper_coev.protocol import initial_state_hash
                return obs, state, avail, {**cur_spec.get("meta", {}), "initial_state_hash": initial_state_hash(env)}
            except CannotResetException:
                continue
        raise RuntimeError(f"Worker {worker_id} failed to reset SC2 after 8 attempts")

    try:
        while True:
            cmd, payload = _recv_obj(r_fd)
            if cmd == "env_info":
                _send_obj(w_fd, env.get_env_info())
            elif cmd == "eval_reset":
                spec, strict_restart = payload
                _send_obj(w_fd, _do_reset(spec, strict_restart))
            elif cmd == "reset":
                _send_obj(w_fd, _do_reset(payload))
            elif cmd == "step":
                reward, terminated, info = env.step(payload)
                if terminated:
                    win = bool(info.get("battle_won", False))
                    obs_term = np.asarray(env.get_obs(), dtype=np.float32)
                    avail_term = np.asarray(env.get_avail_actions(), dtype=np.float32)
                    _send_obj(w_fd, (obs_term, None, avail_term, float(reward), True, {"battle_won": win, **info}))
                else:
                    obs = np.asarray(env.get_obs(), dtype=np.float32)
                    state = np.asarray(env.get_state(), dtype=np.float32)
                    avail = np.asarray(env.get_avail_actions(), dtype=np.float32)
                    _send_obj(w_fd, (obs, state, avail, float(reward), False, info))
            elif cmd == "close":
                break
            else:
                raise ValueError(f"Unknown cmd: {cmd}")
    except EOFError:
        pass
    finally:
        try:
            env.close()
        except Exception:
            pass
        for fd in (r_fd, w_fd):
            try:
                os.close(fd)
            except Exception:
                pass


if __name__ == "__main__":
    main()
