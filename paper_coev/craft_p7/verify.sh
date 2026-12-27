set -eu
source paper_coev/craft_p7/env.sh
env -u LD_LIBRARY_PATH -u JAX_PLATFORMS -u XLA_FLAGS baselines/.venv-marl/bin/python -Bu "$V/verify7.py" "$@"
