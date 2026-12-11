# Work order #L-14 shared environment: the iron-rule block, verbatim in effect, plus paths and small helpers.
export PYTHONDONTWRITEBYTECODE=1
export TMPDIR=/home/ubuntu/yunpan/RSI-STAR/baselines/.tmp_l14
export XDG_CACHE_HOME=/home/ubuntu/yunpan/RSI-STAR/baselines/.cache_l14
export CUDA_CACHE_PATH=/home/ubuntu/yunpan/RSI-STAR/baselines/.cache_l14/cuda
export TORCH_HOME=/home/ubuntu/yunpan/RSI-STAR/baselines/.cache_l14/torch
export WANDB_MODE=disabled
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
unset http_proxy https_proxy HTTP_PROXY HTTPS_PROXY all_proxy ALL_PROXY
mkdir -p "$TMPDIR" "$XDG_CACHE_HOME" "$CUDA_CACHE_PATH" "$TORCH_HOME"
export L14_TAG=${L14_TAG:-l14_20261209}
export L14_T0=${L14_T0:-$(cat /home/ubuntu/yunpan/RSI-STAR/baselines/scripts/l14_state/T0 2>/dev/null || date +%s)}
export L14_BASE=/home/ubuntu/yunpan/RSI-STAR/baselines
export L14_STATE=$L14_BASE/scripts/l14_state
export L14_RUNS=$L14_BASE/runs/l14_protoss_400k_s101
export MARL_PY=/home/ubuntu/yunpan/RSI-STAR/baselines/.venv-marl/bin/python
export SC2PY=$MARL_PY
export L14_STOP=$L14_STATE/STOP
l14_elapsed() { echo $(( $(date +%s) - L14_T0 )); }
l14_sc2() { ls -l /proc/[0-9]*/exe 2>/dev/null | grep -c 'SC2_x64'; }
export TRAINPY=$MARL_PY
export L14_S=/home/ubuntu/yunpan/RSI-STAR/artifacts/protoss95_glm_20261125
