# Work order #L-15 shared environment: the iron-rule block verbatim (set first in every launcher), then paths.
export PYTHONDONTWRITEBYTECODE=1
export TMPDIR=/home/ubuntu/yunpan/RSI-STAR/.tmp_l15
export MPLCONFIGDIR=/home/ubuntu/yunpan/RSI-STAR/.cache_l15/mpl
export XDG_CACHE_HOME=/home/ubuntu/yunpan/RSI-STAR/.cache_l15/xdg
export CUDA_CACHE_PATH=/home/ubuntu/yunpan/RSI-STAR/.cache_l15/cuda
export TORCH_HOME=/home/ubuntu/yunpan/RSI-STAR/.cache_l15/torch
export WANDB_MODE=disabled
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
export SC2PATH=/home/ubuntu/yunpan/StarCraftII
unset http_proxy https_proxy HTTP_PROXY HTTPS_PROXY all_proxy ALL_PROXY
mkdir -p "$TMPDIR" "$MPLCONFIGDIR" "$XDG_CACHE_HOME" "$CUDA_CACHE_PATH" "$TORCH_HOME"
# No external LLM API in this work order: no key and no token reaches any step process.
unset GEMINI_API_KEY GOOGLE_API_KEY GOOGLE_GENAI_API_KEY OPENAI_API_KEY ANTHROPIC_API_KEY ZCODE_OFFICIAL_ENDPOINT_TOKEN
export L15_TAG=${L15_TAG:-l15_20261210}
export L15_T0=${L15_T0:-$(cat /home/ubuntu/yunpan/RSI-STAR/baselines/scripts/l15_state/T0 2>/dev/null || date +%s)}
export L15_ROOT=/home/ubuntu/yunpan/RSI-STAR
export L15_BASE=$L15_ROOT/baselines
export L15_STATE=$L15_BASE/scripts/l15_state
export L15_RUNS=$L15_BASE/runs/l15_protoss_v2_s101
export L15_LOGS=$L15_RUNS/logs
export MARL_PY=$L15_BASE/.venv-marl/bin/python
export PYTHONPATH=$L15_ROOT${PYTHONPATH:+:$PYTHONPATH}
l15_sc2() { ps aux | grep -c '[S]C2_x64'; }
