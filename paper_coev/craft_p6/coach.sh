set -eu
source paper_coev/craft_p6/env.sh
export http_proxy=http://127.0.0.1:7897 https_proxy=http://127.0.0.1:7897 HTTP_PROXY=http://127.0.0.1:7897 HTTPS_PROXY=http://127.0.0.1:7897
env -u LD_LIBRARY_PATH -u JAX_PLATFORMS -u XLA_FLAGS baselines/.venv-marl/bin/python -Bu "$V/queue6.py" "$@"
