# Source before running native games: the interactive shell exports an HTTP proxy that
# websocket-client would otherwise use for the loopback SC2 websocket.
unset http_proxy https_proxy HTTP_PROXY HTTPS_PROXY all_proxy ALL_PROXY
export no_proxy=127.0.0.1,localhost NO_PROXY=127.0.0.1,localhost
export SC2PATH=/home/ubuntu/yunpan/RSI-STAR/StarCraftII
export PYTHONDONTWRITEBYTECODE=1 OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
PY=/home/ubuntu/yunpan/RSI-STAR/SMAC_skills/sc2_skill_adapter/.venv/bin/python

# Every temporary file of every process started from this shell stays inside the study directory.
export TMPDIR=/home/ubuntu/yunpan/RSI-STAR/artifacts/protoss95_glm_20261125/trials/tmp
mkdir -p "$TMPDIR"
