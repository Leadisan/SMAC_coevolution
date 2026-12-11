"""Unified runtime hygiene, standard SMACv2 configs, OOD splits, and physical unit attributes."""
from __future__ import annotations

import os
from pathlib import Path
import sys
import tempfile

ROOT = Path("/home/ubuntu/yunpan/RSI-STAR")
PKG_ROOT = Path(__file__).resolve().parent
TMP_ROOT = PKG_ROOT / ".tmp"
CACHE_ROOT = PKG_ROOT / ".cache"
SC2_PATH = ROOT / "StarCraftII"
SMACV2_ROOT = ROOT / "baselines/repos/smacv2"
SMAC_MAP_DIR = SMACV2_ROOT / "smacv2/env/starcraft2/maps/SMAC_Maps"
CONDA_PY311_SP = ROOT / ".conda/lib/python3.11/site-packages"


def configure_runtime() -> None:
    """Enforce zero root-disk writes, proxy cleanup, and unified torch+smacv2 imports."""
    TMP_ROOT.mkdir(parents=True, exist_ok=True)
    CACHE_ROOT.mkdir(parents=True, exist_ok=True)
    os.environ["PYTHONDONTWRITEBYTECODE"] = "1"
    os.environ["TMPDIR"] = str(TMP_ROOT)
    os.environ["XDG_CACHE_HOME"] = str(CACHE_ROOT)
    os.environ["CUDA_CACHE_PATH"] = str(CACHE_ROOT / "cuda")
    os.environ["TORCH_HOME"] = str(CACHE_ROOT / "torch")
    os.environ["SC2PATH"] = str(SC2_PATH)
    os.environ["PROTOCOL_BUFFERS_PYTHON_IMPLEMENTATION"] = "python"
    os.environ.setdefault("OMP_NUM_THREADS", "1")
    os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
    os.environ.setdefault("MKL_NUM_THREADS", "1")
    for key in ("http_proxy", "https_proxy", "HTTP_PROXY", "HTTPS_PROXY", "all_proxy", "ALL_PROXY"):
        os.environ.pop(key, None)
    tempfile.tempdir = str(TMP_ROOT)
    for extra in (str(SMACV2_ROOT), str(CONDA_PY311_SP), str(ROOT)):
        if extra not in sys.path:
            sys.path.append(extra)


# Universal physical combat attributes (normalized) for cross-composition / OOD reasoning
UNIT_ATTRIBUTES = {
    "protoss": {
        "stalker":  dict(kind=0, hp=80.0,  shield=80.0,  range=6.0, speed=4.13, melee=0, ranged=1, splash=0, healer=0),
        "zealot":   dict(kind=1, hp=100.0, shield=50.0,  range=0.1, speed=3.15, melee=1, ranged=0, splash=0, healer=0),
        "colossus": dict(kind=2, hp=200.0, shield=150.0, range=7.0, speed=3.15, melee=0, ranged=1, splash=1, healer=0),
    },
    "terran": {
        "marine":   dict(kind=0, hp=45.0,  shield=0.0,   range=5.0, speed=3.15, melee=0, ranged=1, splash=0, healer=0),
        "marauder": dict(kind=1, hp=125.0, shield=0.0,   range=6.0, speed=3.15, melee=0, ranged=1, splash=0, healer=0),
        "medivac":  dict(kind=2, hp=150.0, shield=0.0,   range=4.0, speed=3.50, melee=0, ranged=0, splash=0, healer=1),
    },
    "zerg": {
        "zergling":  dict(kind=0, hp=35.0, shield=0.0,   range=0.1, speed=4.13, melee=1, ranged=0, splash=0, healer=0),
        "hydralisk": dict(kind=1, hp=90.0, shield=0.0,   range=5.0, speed=3.15, melee=0, ranged=1, splash=0, healer=0),
        "baneling":  dict(kind=2, hp=30.0, shield=0.0,   range=0.25, speed=3.50, melee=1, ranged=0, splash=1, healer=0),
    },
}

RACE_META = {
    "protoss": dict(
        map_name="10gen_protoss",
        unit_types=["stalker", "zealot", "colossus"],
        weights=[0.45, 0.45, 0.10],
        exception_unit_types=[],
        rare_unit="colossus",
        rare_idx=2,
    ),
    "terran": dict(
        map_name="10gen_terran",
        unit_types=["marine", "marauder", "medivac"],
        weights=[0.45, 0.45, 0.10],
        exception_unit_types=["medivac"],
        rare_unit="medivac",
        rare_idx=2,
    ),
    "zerg": dict(
        map_name="10gen_zerg",
        unit_types=["zergling", "hydralisk", "baneling"],
        weights=[0.45, 0.45, 0.10],
        exception_unit_types=["baneling"],
        rare_unit="baneling",
        rare_idx=2,
    ),
}


def build_distribution_config(race: str = "protoss", regime: str = "in_dist", n_units: int = 5) -> dict:
    """Return standard SMACv2 distribution_config for in-distribution or structural OOD splits.

    Regimes:
      - in_dist: standard SMACv2 (surrounded_and_reflect p=0.5, standard weights).
      - train_reflect: reflect_position spawns ONLY (for OOD-Spawn generalization).
      - ood_spawn_surrounded: surrounded spawns ONLY (strictly disjoint from train_reflect).
      - spread_curriculum: surrounded-heavy (p=0.85) for targeted spread exploration contracts.
      - rare_heavy_curriculum: boosted rare-unit weights ([0.35, 0.35, 0.30]) for targeted splash/healer contracts.
    """
    if race not in RACE_META:
        raise ValueError(f"Unsupported race: {race}")
    meta = RACE_META[race]
    weights = list(meta["weights"])
    start_cfg = {"dist_type": "surrounded_and_reflect", "p": 0.5, "map_x": 32, "map_y": 32}

    if regime == "in_dist":
        pass
    elif regime == "train_reflect" or regime == "pure_reflect":
        start_cfg = {"dist_type": "reflect_position", "map_x": 32, "map_y": 32}
    elif regime == "ood_spawn_surrounded" or regime == "pure_surrounded":
        start_cfg = {"dist_type": "surrounded", "map_x": 32, "map_y": 32}
    elif regime == "spread_curriculum":
        # In SurroundedAndReflectPositionDistribution, p <= p_threshold => reflect_position (spread)
        start_cfg = {"dist_type": "surrounded_and_reflect", "p": 0.85, "map_x": 32, "map_y": 32}
    elif regime == "surrounded_curriculum":
        # p > p_threshold => surrounded (compact center surrounded on 1-4 diagonals)
        start_cfg = {"dist_type": "surrounded_and_reflect", "p": 0.15, "map_x": 32, "map_y": 32}
    elif regime in ("rare_heavy_curriculum", "pure_with_rare"):
        weights = [0.35, 0.35, 0.30]
    elif regime == "melee_heavy_curriculum":
        if race == "zerg":
            weights = [0.65, 0.25, 0.10]
        else:
            weights = [0.25, 0.65, 0.10]
    elif regime == "train_ood_roster":
        # Roster filter (rare_count <= 1) enforced in EpisodeFactory; standard weights
        pass
    elif regime == "ood_roster":
        # Boosted sampling + strict filter (rare_count >= 2) so reset never stalls
        weights = [0.30, 0.30, 0.40]
    else:
        raise ValueError(f"Unknown regime: {regime}")

    team_gen = {
        "dist_type": "weighted_teams",
        "unit_types": list(meta["unit_types"]),
        "weights": weights,
        "observe": True,
        "n_units": int(n_units),
        "n_enemies": int(n_units),
        "env_key": "team_gen",
    }
    if meta["exception_unit_types"]:
        team_gen["exception_unit_types"] = list(meta["exception_unit_types"])

    start_cfg = dict(start_cfg)
    start_cfg["n_units"] = int(n_units)
    start_cfg["n_enemies"] = int(n_units)
    start_cfg["env_key"] = "start_positions"

    return {
        "n_units": int(n_units),
        "n_enemies": int(n_units),
        "team_gen": team_gen,
        "start_positions": start_cfg,
    }


def build_official_smacv2_kwargs(race: str = "protoss", regime: str = "in_dist", n_units: int = 5, seed: int = 0) -> dict:
    """Return exact official SMACv2 env_args matching sc2_gen_*.yaml."""
    meta = RACE_META[race]
    cap_cfg = build_distribution_config(race=race, regime=regime, n_units=n_units)
    return dict(
        map_name=meta["map_name"],
        capability_config=cap_cfg,
        continuing_episode=False,
        difficulty="7",
        move_amount=2,
        obs_all_health=True,
        obs_instead_of_state=False,
        obs_last_action=False,
        obs_own_health=True,
        obs_pathing_grid=False,
        obs_terrain_height=False,
        obs_timestep_number=False,
        obs_own_pos=True,
        conic_fov=False,
        use_unit_ranges=True,
        min_attack_range=2,
        num_fov_actions=12,
        reward_death_value=10,
        reward_defeat=0,
        reward_negative_scale=0.5,
        reward_only_positive=True,
        reward_scale=True,
        reward_scale_rate=20,
        reward_sparse=False,
        reward_win=200,
        state_last_action=True,
        state_timestep_number=False,
        step_mul=8,
        heuristic_ai=False,
        debug=False,
        prob_obs_enemy=1.0,
        replay_dir="",
        replay_prefix="",
        seed=int(seed),
    )
