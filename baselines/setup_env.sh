#!/usr/bin/env bash
set -euo pipefail
BASE=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)
export PYTHONDONTWRITEBYTECODE=1 CUDA_VISIBLE_DEVICES='' OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
export TMPDIR="$BASE/.tmp_g12" PIP_CACHE_DIR="$BASE/.cache/pip" XDG_CACHE_HOME="$BASE/.cache"
mkdir -p "$TMPDIR" "$PIP_CACHE_DIR" "$BASE/audits"
SOURCE_PY=/home/ubuntu/yunpan/miniconda3/envs/competition/bin/python
if [ ! -x "$BASE/.venv-marl/bin/python" ]; then "$SOURCE_PY" -m venv --system-site-packages "$BASE/.venv-marl"; fi
"$BASE/.venv-marl/bin/python" -B - "$BASE" <<'PY'
import sys, pathlib
base=pathlib.Path(sys.argv[1]); site=base/'.venv-marl/lib/python3.11/site-packages'
# Append only a matching Python 3.11 environment. Never mix the adapter's 3.10 site-packages.
(site/'research_sources.pth').write_text(str(base/'repos/smacv2')+'\n'+str(base.parent/'.conda/lib/python3.11/site-packages')+'\n')
PY
"$BASE/.venv-marl/bin/python" -B -m pip install -r "$BASE/requirements_g12.txt"
"$BASE/.venv-marl/bin/python" -B -m pip freeze > "$BASE/audits/environment_freeze.txt"
"$BASE/.venv-marl/bin/python" -B -c 'import torch,pysc2,smacv2; print("torch",torch.__version__,"pysc2",pysc2.__file__,"smacv2",smacv2.__file__)'
