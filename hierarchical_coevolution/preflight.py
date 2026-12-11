"""Read-only dependency probes; does not launch SC2, call models or install packages."""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import subprocess


ROOT = Path(__file__).resolve().parents[1]
SIMULATION_PYTHON = ROOT / "SMAC_skills/sc2_skill_adapter/.venv/bin/python"
LEARNING_PYTHON = ROOT.parent / "miniconda3/envs/competition/bin/python"

PROBE = r'''
import importlib.util
import json
import sys
import warnings

result = {
    "python_version": sys.version.split()[0],
    "modules": {},
    "torch_cpu": {"tested": False},
}
for name in ("numpy", "pysc2", "s2clientprotocol", "smacv2", "torch", "yaml"):
    try:
        result["modules"][name] = importlib.util.find_spec(name) is not None
    except (ImportError, ValueError, AttributeError):
        result["modules"][name] = False
if result["modules"]["torch"]:
    try:
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            import torch
            result["torch_cpu"] = {
                "tested": True,
                "version": str(torch.__version__),
                "tensor_sum": float(torch.ones(2, device="cpu").sum()),
                "cuda_available": bool(torch.cuda.is_available()),
                "cuda_device_count": int(torch.cuda.device_count()),
            }
    except Exception as exc:
        result["torch_cpu"] = {"tested": True, "error_type": type(exc).__name__}
print(json.dumps(result, sort_keys=True))
'''


def probe_interpreter(path: Path) -> dict:
    """Probe only named public modules; never read credentials or emit environment values."""
    result = {"interpreter": str(path), "exists": path.is_file()}
    if not result["exists"]:
        return {**result, "status": "missing"}
    try:
        process = subprocess.run(
            [str(path), "-I", "-c", PROBE],
            cwd=str(ROOT), capture_output=True, text=True, timeout=30,
            check=False,
        )
        result["exit_code"] = process.returncode
        if process.returncode != 0:
            return {**result, "status": "probe_failed"}
        payload = json.loads(process.stdout)
        if not isinstance(payload, dict):
            raise ValueError("probe output must be an object")
        result.update(payload)
        result["status"] = "ok"
    except (OSError, subprocess.TimeoutExpired, ValueError) as exc:
        result.update(status="probe_failed", error_type=type(exc).__name__)
    return result


def build_report(sim_python: Path, learner_python: Path) -> dict:
    simulation = probe_interpreter(sim_python)
    learning = probe_interpreter(learner_python)
    required_sim = ("numpy", "pysc2", "s2clientprotocol", "yaml")
    sim_modules = simulation.get("modules", {})
    learn_modules = learning.get("modules", {})
    cpu_ready = learning.get("torch_cpu", {}).get("tensor_sum") == 2.0
    paths = {
        name: (ROOT / relative).is_file()
        for name, relative in {
            "replayable_environment": "SMAC_skills/sc2_skill_adapter/bridge/environment.py",
            "legal_payload_builder": "SMAC_skills/sc2_skill_adapter/bridge/policy.py",
            "episode_runner": "SMAC_skills/sc2_skill_adapter/bridge/runner.py",
            "smacv2_environment": "smacv2/smacv2/env/starcraft2/starcraft2.py",
        }.items()
    }
    return {
        "schema_version": 1,
        "scope": "read_only_dependencies_and_cpu_tensor_probe_not_training_or_SC2_launch",
        "simulation": simulation,
        "learning": learning,
        "source_paths_present": paths,
        "simulation_dependencies_present": all(sim_modules.get(k, False) for k in required_sim),
        "smacv2_source_available": paths["smacv2_environment"],
        "smacv2_import_boundary": "The adapter adds the sibling smacv2 source path explicitly; an isolated interpreter need not find it as an installed package.",
        "cpu_learning_available": cpu_ready,
        "learner_has_simulation_dependencies": all(learn_modules.get(k, False) for k in (*required_sim, "smacv2")),
        "mappo_training_implementation_verified": False,
        "SC2_launch_tested": False,
        "trained_checkpoint_created": False,
        "recommended_boundary": "Separate SC2 sampler and CPU learner processes; no cross-version binary imports.",
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--sim-python", type=Path, default=SIMULATION_PYTHON)
    parser.add_argument("--learner-python", type=Path, default=LEARNING_PYTHON)
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    report = build_report(args.sim_python, args.learner_python)
    encoded = json.dumps(report, ensure_ascii=False, indent=2) + "\n"
    if args.output:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        with args.output.open("x", encoding="utf-8") as target:
            target.write(encoded)
    print(encoded, end="")


if __name__ == "__main__":
    main()
