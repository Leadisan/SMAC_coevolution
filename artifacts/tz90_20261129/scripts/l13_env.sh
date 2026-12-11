# Work order #L-12 shared environment: the iron-rule block, verbatim in effect. Sourced by every L-12 launcher.
export PYTHONDONTWRITEBYTECODE=1
export TMPDIR=/home/ubuntu/yunpan/RSI-STAR/.tmp_l13
export MPLCONFIGDIR=/home/ubuntu/yunpan/RSI-STAR/.cache_l13/mpl
export XDG_CACHE_HOME=/home/ubuntu/yunpan/RSI-STAR/.cache_l13/xdg
export CUDA_CACHE_PATH=/home/ubuntu/yunpan/RSI-STAR/.cache_l13/cuda
export TORCH_HOME=/home/ubuntu/yunpan/RSI-STAR/.cache_l13/torch
export HF_HOME=/home/ubuntu/yunpan/RSI-STAR/.cache_l13/hf
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
unset http_proxy https_proxy HTTP_PROXY HTTPS_PROXY all_proxy ALL_PROXY
mkdir -p "$TMPDIR" "$MPLCONFIGDIR" "$XDG_CACHE_HOME" "$CUDA_CACHE_PATH" "$TORCH_HOME" "$HF_HOME"
export L13_TAG=${L13_TAG:-l13_20261208}
export L13_T0=${L13_T0:-$(cat /home/ubuntu/yunpan/RSI-STAR/artifacts/tz90_20261129/scripts/l13_state/T0 2>/dev/null || date +%s)}
export L13_RS=/home/ubuntu/yunpan/RSI-STAR
export L13_STATE=$L13_RS/artifacts/tz90_20261129/scripts/l13_state
export L13_STOP=$L13_STATE/STOP
export L13_S=$L13_RS/artifacts/protoss95_glm_20261125
export L13_TZ=$L13_RS/artifacts/tz90_20261129
export PYTHONPATH=$L13_S:$L13_RS
export SC2PY=$L13_RS/SMAC_skills/sc2_skill_adapter/.venv/bin/python
export TRAINPY=$L13_RS/../miniconda3/envs/competition/bin/python
l13_elapsed() { echo $(( $(date +%s) - L13_T0 )); }
l13_hhmm() { printf '%d:%02d' $(( $(l13_elapsed) / 3600 )) $(( $(l13_elapsed) % 3600 / 60 )); }
l13_sc2() { ls -l /proc/[0-9]*/exe 2>/dev/null | grep -c 'SC2_x64'; }
l13_free_data_mb() { df -BM --output=avail /home/ubuntu/yunpan | tail -1 | tr -dc '0-9'; }
l13_free_root_mb() { df -BM --output=avail / | tail -1 | tr -dc '0-9'; }
