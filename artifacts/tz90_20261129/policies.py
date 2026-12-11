"""Policy registry for Terran and Zerg experiments in tz90_20261129.

Frozen incumbents are loaded read-only from historical directories without
mutating any frozen files or leaking process-wide imports between races.
"""
import importlib.util
import sys
from pathlib import Path

ROOT = Path("/home/ubuntu/yunpan/RSI-STAR")
HERE = Path(__file__).resolve().parent


def _load_terran_incumbent():
    t_new = str(ROOT / "artifacts/cycle_20261122/terran")
    t_old = str(ROOT / "artifacts/races_20261121/terran")
    for p in (t_old, t_new):
        if p not in sys.path:
            sys.path.insert(0, p)
    import join_line
    pol = join_line.TeamPolicy()
    pol.needs_base = True
    return pol


def _load_zerg_incumbent():
    z_dir = str(ROOT / "artifacts/races_20261121/zerg")
    if z_dir not in sys.path:
        sys.path.insert(0, z_dir)
    import forecast
    pol = forecast.Policy("forecast")
    pol.needs_base = False
    return pol


def make_policy(race: str, arm: str):
    if race == "terran":
        if arm == "incumbent":
            return _load_terran_incumbent()
        if arm.startswith("t_"):
            mod_name, _, variant = arm.partition(":")
            mod_path = HERE / "terran" / f"{mod_name}.py"
            if not mod_path.exists():
                raise ValueError(f"Unknown Terran module: {mod_path}")
            if str(HERE / "terran") not in sys.path:
                sys.path.insert(0, str(HERE / "terran"))
            spec = importlib.util.spec_from_file_location(f"tz90_t_{mod_name}", mod_path)
            mod = importlib.util.module_from_spec(spec)
            spec.loader.exec_module(mod)
            return mod.make_policy(variant)
        raise ValueError(f"Unknown Terran arm: {arm}")
    elif race == "zerg":
        if arm == "incumbent":
            return _load_zerg_incumbent()
        if arm.startswith("z_"):
            mod_name, _, variant = arm.partition(":")
            mod_path = HERE / "zerg" / f"{mod_name}.py"
            if not mod_path.exists():
                raise ValueError(f"Unknown Zerg module: {mod_path}")
            if str(HERE / "zerg") not in sys.path:
                sys.path.insert(0, str(HERE / "zerg"))
            spec = importlib.util.spec_from_file_location(f"tz90_z_{mod_name}", mod_path)
            mod = importlib.util.module_from_spec(spec)
            spec.loader.exec_module(mod)
            return mod.make_policy(variant)
        raise ValueError(f"Unknown Zerg arm: {arm}")
    else:
        raise ValueError(f"Unsupported race: {race}")
