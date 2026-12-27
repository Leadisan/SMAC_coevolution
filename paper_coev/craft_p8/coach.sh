set -eu
source paper_coev/craft_p8/env.sh
export http_proxy="${http_proxy:-http://127.0.0.1:17897}" https_proxy="${https_proxy:-http://127.0.0.1:17897}" HTTP_PROXY="${HTTP_PROXY:-http://127.0.0.1:17897}" HTTPS_PROXY="${HTTPS_PROXY:-http://127.0.0.1:17897}"
env -u LD_LIBRARY_PATH -u JAX_PLATFORMS -u XLA_FLAGS baselines/.venv-marl/bin/python -Bu "$V/coach7.py" "$@"
