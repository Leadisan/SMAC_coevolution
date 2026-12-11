"""Pure CPU unit tests for #C-1 baseline bridges: launch_recent.py & eval_official_on_panel.py.

ZERO SC2 launches, ZERO GPU usage, ZERO writes to root disk.
"""
from __future__ import annotations

import json
import shutil
import sys
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import torch

BASE_ROOT = Path(__file__).resolve().parent
PROJECT_ROOT = BASE_ROOT.parent
for p in (str(PROJECT_ROOT), str(BASE_ROOT)):
    if p not in sys.path:
        sys.path.insert(0, p)

from eval_official_on_panel import (
    OfficialDMAWMAdapter,
    OfficialMAPPOAdapter,
    OfficialR3DMAdapter,
    PyMARL2QMIXAdapter,
    evaluate_official_on_panel,
)
from launch_recent import build_dmawm_config, build_r3dm_config, prepare_dmawm, prepare_r3dm
from paper_coev.protocol import assert_paired, digest, paired_stats
from paper_coev.vec_env import generate_frozen_panel, get_obs_layout

TMP_DIR = BASE_ROOT / ".tmp_c1_tests"


class _MockUnit:
    def __init__(self, unit_type: int, x: float, y: float):
        self.unit_type = unit_type
        self.pos = SimpleNamespace(x=x, y=y)
        self.health = 80.0
        self.shield = 80.0
        self.energy = 0.0
        self.weapon_cooldown = 0.0


class _MockSMACv2Env:
    """Deterministic CPU mock matching FilteredSMACv2Env + StarCraft2Env interface."""

    def __init__(self, race="protoss", suite="main_test", study="main", cases=None, strict_restart=True):
        self.race = race
        self.cases = cases or []
        self.strict_restart = strict_restart
        self.idx = -1
        self.step_i = 0
        self.lay = get_obs_layout(race, 5)
        self.n_agents = 5
        self.n_actions = 11
        self.obs_shape = self.lay["total"]
        self.state_shape = 130
        self.episode_limit = 5
        self.agents = {}
        self.enemies = {}
        self.audit = {}

    def get_env_info(self):
        return {
            "n_agents": self.n_agents,
            "n_actions": self.n_actions,
            "obs_shape": self.obs_shape,
            "state_shape": self.state_shape,
            "episode_limit": self.episode_limit,
        }

    def reset(self):
        self.idx += 1
        self.step_i = 0
        c = self.cases[self.idx]
        ally_pos = c["reset_config"]["ally_start_positions"]["item"]
        enemy_pos = c["reset_config"]["enemy_start_positions"]["item"]
        self.agents = {i: _MockUnit(74, float(ally_pos[i][0]), float(ally_pos[i][1])) for i in range(5)}
        self.enemies = {i: _MockUnit(74, float(enemy_pos[i][0]), float(enemy_pos[i][1])) for i in range(5)}
        self.audit = {"case_id": c["case_id"], "initial_state_hash": digest({"idx": self.idx, "seed": c["seed"]})}

    def get_obs(self):
        obs = np.zeros((self.n_agents, self.obs_shape), dtype=np.float32)
        own_s = self.lay["own_start"]
        for i in range(self.n_agents):
            obs[i, own_s] = 1.0
            obs[i, own_s + 1] = 1.0
            obs[i, own_s + 2] = self.agents[i].pos.x / 32.0
            obs[i, own_s + 3] = self.agents[i].pos.y / 32.0
            obs[i, own_s + 4] = 1.0
        return obs

    def get_state(self):
        return np.ones((self.state_shape,), dtype=np.float32) * (0.1 * (self.step_i + 1))

    def get_avail_actions(self):
        avail = np.ones((self.n_agents, self.n_actions), dtype=np.float32)
        avail[:, 0] = 0.0
        avail[:, 10] = 0.0  # forbid slot 10 to verify strict action legality
        return avail

    def step(self, actions):
        self.step_i += 1
        done = self.step_i >= 3
        # Deterministic outcome depending on sum of actions + case index
        won = bool(done and ((sum(int(a) for a in actions) + self.idx) % 2 == 0))
        return 1.5, done, {"battle_won": won}

    def close(self):
        pass


def test_prepare_recent_launchers() -> None:
    dmawm_cfg = build_dmawm_config("protoss", "main", 405000, 101, "cpu", TMP_DIR / "dmawm_prep")
    res_d = prepare_dmawm(dmawm_cfg)
    assert res_d["status"] == "configuration_and_model_ready"
    assert res_d["wm_params"] > 0 and res_d["actor_params"] > 0
    assert res_d["config"]["logging"]["use_wandb"] is False

    r3dm_cfg = build_r3dm_config("protoss", "main", 400000, 101, "cpu", TMP_DIR / "r3dm_prep")
    res_r = prepare_r3dm(r3dm_cfg)
    assert res_r["status"] == "configuration_and_model_ready"
    assert res_r["q_net_params"] > 0 and res_r["wm_params"] > 0
    assert res_r["config"]["dyn_config"]["reward_imagine_steps"] == 2
    assert res_r["config"]["args"]["wandb"] is False


def test_unified_panel_eval_and_checkpoint_roundtrip() -> None:
    shutil.rmtree(TMP_DIR, ignore_errors=True)
    TMP_DIR.mkdir(parents=True, exist_ok=True)
    panel = generate_frozen_panel(TMP_DIR / "panel6.json", "protoss", "in_dist", n_episodes=6, seed=99001, overwrite=True)
    env_info = {"n_agents": 5, "n_actions": 11, "obs_shape": 92, "state_shape": 130, "episode_limit": 5}
    dev = torch.device("cpu")

    # Create real saved checkpoints for all 4 algorithms, then reload & evaluate via evaluate_official_on_panel
    ckpts = {}

    # 1. QMIX checkpoint
    q_dir = TMP_DIR / "ckpt_qmix"
    q_dir.mkdir(parents=True, exist_ok=True)
    q_ad = PyMARL2QMIXAdapter(None, "protoss", dev, env_info)
    q_ad.mac.save_models(str(q_dir))
    ckpts["qmix"] = q_dir

    # 2. MAPPO checkpoint (including obs_rms!)
    m_dir = TMP_DIR / "ckpt_mappo"
    m_dir.mkdir(parents=True, exist_ok=True)
    m_ad = OfficialMAPPOAdapter(None, "protoss", dev, env_info)
    m_ad.mac.save_models(str(m_dir))
    ckpts["mappo"] = m_dir

    # 3. DMAWM checkpoint (elements.Checkpoint)
    d_root = TMP_DIR / "ckpt_dmawm_run"
    d_ckpt = d_root / "ckpt"
    d_ckpt.mkdir(parents=True, exist_ok=True)
    d_ad = OfficialDMAWMAdapter(None, "protoss", dev, env_info)
    import elements
    ck = elements.Checkpoint(directory=str(d_ckpt))
    ck.wm = d_ad.wm
    for i in range(5):
        setattr(ck, f"actor_{i}", d_ad.actors[i])
    ck.save()
    ckpts["dmawm"] = d_ckpt

    # 4. R3DM checkpoint
    r_file = TMP_DIR / "r3dm_checkpoint.pt"
    r_ad = OfficialR3DMAdapter(None, "protoss", dev, env_info)
    r_cfg = build_r3dm_config("protoss", "main", 1000, 0, "cpu", TMP_DIR / "r3dm_dummy")
    a_dict = dict(r_cfg["args"])
    a_dict.update(N=5, obs_dim=92, state_dim=130, action_dim=11, episode_limit=5, device="cpu")
    torch.save(
        {
            "algorithm": "r3dm",
            "args": a_dict,
            "dyn_config": r_cfg["dyn_config"],
            "env_info": env_info,
            "eval_Q_net": r_ad.agent.eval_Q_net.state_dict(),
            "role_embedding_net": r_ad.agent.RECL.role_embedding_net.state_dict(),
            "agent_embedding_net": r_ad.agent.RECL.agent_embedding_net.state_dict(),
            "eval_mix_net": r_ad.agent.eval_mix_net.state_dict(),
        },
        r_file,
    )
    ckpts["r3dm"] = r_file

    results = {}
    for alg in ("qmix", "mappo", "dmawm", "r3dm"):
        out_p = TMP_DIR / f"eval_{alg}.json"
        res = evaluate_official_on_panel(
            algorithm=alg,
            checkpoint=ckpts[alg],
            panel=panel,
            output=out_p,
            device_str="cpu",
            strict_restart=True,
            env_factory=lambda **kw: _MockSMACv2Env(**kw),
        )
        assert res["n"] == 6 and res["strict_restart"] is True
        assert len(res["episodes"]) == 6
        assert all(len(e["initial_state_hash"]) == 64 for e in res["episodes"])
        results[alg] = res

    # Verify exact pairing compatibility across all 4 official baseline outputs!
    for other in ("mappo", "dmawm", "r3dm"):
        assert_paired(results["qmix"], results[other])
        mc = paired_stats(results["qmix"], results[other])
        assert mc["n"] == 6 and 0.0 <= mc["p_value"] <= 1.0

    # Verify deterministic repeatability for qmix
    res_q2 = evaluate_official_on_panel(
        algorithm="qmix",
        checkpoint=ckpts["qmix"],
        panel=panel,
        output=TMP_DIR / "eval_qmix_repeat.json",
        device_str="cpu",
        strict_restart=True,
        env_factory=lambda **kw: _MockSMACv2Env(**kw),
    )
    assert results["qmix"]["outcomes"] == res_q2["outcomes"]
    shutil.rmtree(TMP_DIR, ignore_errors=True)


def main() -> None:
    test_prepare_recent_launchers()
    print("PASS: test_prepare_recent_launchers", flush=True)
    test_unified_panel_eval_and_checkpoint_roundtrip()
    print("PASS: test_unified_panel_eval_and_checkpoint_roundtrip", flush=True)
    print("ALL 2/2 C-1 BASELINE BRIDGE CPU UNIT TESTS PASSED!", flush=True)


if __name__ == "__main__":
    main()
