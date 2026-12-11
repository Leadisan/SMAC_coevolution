#!/usr/bin/env bash
set -euo pipefail
export PYTHONNOUSERSITE=1

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
SKILLS_DIR="${ROOT_DIR}/SMAC_skills"
SMACV2_DIR="${ROOT_DIR}/smacv2"
ADAPTER_DIR="${SKILLS_DIR}/sc2_skill_adapter"
VENV_DIR="${ADAPTER_DIR}/.venv"
BASE_PYTHON="${ROOT_DIR}/.conda-py310/bin/python"
ARTIFACT_DIR="${ROOT_DIR}/artifacts/smac_skills"
SMACV2_PATCH="${ROOT_DIR}/patches/smacv2-visible-rows-v2.patch"
SMACV2_SOURCE="${SMACV2_DIR}/smacv2/env/starcraft2/starcraft2.py"

SKILLS_URL="https://github.com/yszywj/SMAC_skills.git"
SMACV2_URL="https://github.com/oxwhirl/smacv2.git"
SKILLS_REF="${SMAC_SKILLS_REF:-707acbe8c235d436c84a84ab14a22fd5ccc334a7}"
SMACV2_REF="${SMACV2_REF:-577ab5a2cff2391f8df582da5731ea9cd6adf3c6}"

require_checkout() {
  local url="$1"
  local path="$2"
  local ref="$3"

  if [[ ! -d "${path}/.git" ]]; then
    git clone "${url}" "${path}"
    git -C "${path}" checkout --detach "${ref}"
  fi

  if [[ "$(git -C "${path}" rev-parse HEAD)" != "${ref}" ]]; then
    printf 'ERROR: %s is not at the pinned commit %s.\n' "${path}" "${ref}" >&2
    printf 'Current commit: %s\n' "$(git -C "${path}" rev-parse HEAD)" >&2
    printf 'Refusing to rewrite an existing checkout. Use a clean checkout or set the matching ref explicitly.\n' >&2
    return 1
  fi
}

if [[ ! -x "${BASE_PYTHON}" ]]; then
  printf 'ERROR: missing validated Python 3.10 environment: %s\n' "${BASE_PYTHON}" >&2
  printf 'Run ./install_sc2le.sh first.\n' >&2
  exit 1
fi

if [[ ! -x "${ROOT_DIR}/StarCraftII/Versions/Base75689/SC2_x64" ]]; then
  printf 'ERROR: missing StarCraft II 4.10 executable. Run ./install_sc2le.sh first.\n' >&2
  exit 1
fi

require_checkout "${SKILLS_URL}" "${SKILLS_DIR}" "${SKILLS_REF}"
require_checkout "${SMACV2_URL}" "${SMACV2_DIR}" "${SMACV2_REF}"

source_sha="$(sha256sum "${SMACV2_SOURCE}" | cut -d' ' -f1)"
case "${source_sha}" in
  b7d81ddd20d2213f5af5b00266210b46bb78b0bd6534eb6f6e2751d0600d53fa)
    git -C "${SMACV2_DIR}" apply "${SMACV2_PATCH}"
    ;;
  c057257ee7d154cabd9edab4251394b5e746364a6ecedf14d3ade0d9cad81594)
    ;;
  *)
    printf 'ERROR: unexpected SMACv2 observation source hash: %s\n' "${source_sha}" >&2
    printf 'Refusing to apply the visible-rows-v2 patch to an unknown source.\n' >&2
    exit 1
    ;;
esac

if [[ ! -x "${VENV_DIR}/bin/python" ]]; then
  "${BASE_PYTHON}" -m venv "${VENV_DIR}"
fi

"${VENV_DIR}/bin/python" -m pip install -r "${ADAPTER_DIR}/requirements.txt"
"${VENV_DIR}/bin/python" -m pip check

export SC2PATH="${ROOT_DIR}/StarCraftII"
export PYTHONPATH="${ADAPTER_DIR}"
"${VENV_DIR}/bin/python" "${ADAPTER_DIR}/run.py" check

mkdir -p "${ARTIFACT_DIR}"
ROOT_DIR="${ROOT_DIR}" "${VENV_DIR}/bin/python" - <<'PY'
import json
import os
import subprocess
import hashlib
from importlib import metadata
from pathlib import Path

root = Path(os.environ["ROOT_DIR"])

def git(path, *args):
    return subprocess.check_output(
        ["git", "-C", str(path), *args], text=True
    ).strip()

def sha256(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()

packages = ("pysc2", "numpy", "protobuf", "httpx", "PyYAML")
document = {
    "status": "offline_preflight_pass",
    "sc2_path": str(root / "StarCraftII"),
    "repositories": {
        "SMAC_skills": {
            "path": str(root / "SMAC_skills"),
            "remote": git(root / "SMAC_skills", "remote", "get-url", "origin"),
            "commit": git(root / "SMAC_skills", "rev-parse", "HEAD"),
        },
        "smacv2": {
            "path": str(root / "smacv2"),
            "remote": git(root / "smacv2", "remote", "get-url", "origin"),
            "commit": git(root / "smacv2", "rev-parse", "HEAD"),
            "local_patch": {
                "path": str(root / "patches/smacv2-visible-rows-v2.patch"),
                "sha256": sha256(root / "patches/smacv2-visible-rows-v2.patch"),
                "patched_source_sha256": sha256(root / "smacv2/smacv2/env/starcraft2/starcraft2.py"),
                "purpose": "preserve visible enemy rows and never register dead enemies",
            },
        },
    },
    "python": str(root / "SMAC_skills/sc2_skill_adapter/.venv/bin/python"),
    "versions": {name: metadata.version(name) for name in packages},
    "next_gate": "run_smac_smoke.sh",
}
destination = root / "artifacts/smac_skills/integration_provenance.json"
destination.write_text(json.dumps(document, indent=2) + "\n", encoding="utf-8")
print(f"Wrote {destination}")
PY

printf 'SMAC integration preflight PASS. Run %s/run_smac_smoke.sh for a real paired smoke.\n' "${ROOT_DIR}"
