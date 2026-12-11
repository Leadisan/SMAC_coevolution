#!/usr/bin/env bash
set -euo pipefail
export PYTHONNOUSERSITE=1

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
export SC2PATH="${ROOT_DIR}/StarCraftII"

"${ROOT_DIR}/.conda-py310/bin/python" "${ROOT_DIR}/smoke_test.py" \
  2>&1 | tee "${ROOT_DIR}/artifacts/smoke.log"
