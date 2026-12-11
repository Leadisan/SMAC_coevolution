# Work order #L-9 shared environment: the iron-rule block, verbatim in effect. Sourced by every L-9 launcher.
export PYTHONDONTWRITEBYTECODE=1
export TMPDIR=/home/ubuntu/yunpan/RSI-STAR/.tmp_l9
export MPLCONFIGDIR=/home/ubuntu/yunpan/RSI-STAR/.cache_l9/mpl
export XDG_CACHE_HOME=/home/ubuntu/yunpan/RSI-STAR/.cache_l9/xdg
export CUDA_CACHE_PATH=/home/ubuntu/yunpan/RSI-STAR/.cache_l9/cuda
export TORCH_HOME=/home/ubuntu/yunpan/RSI-STAR/.cache_l9/torch
export HF_HOME=/home/ubuntu/yunpan/RSI-STAR/.cache_l9/hf
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
unset http_proxy https_proxy HTTP_PROXY HTTPS_PROXY all_proxy ALL_PROXY
mkdir -p "$TMPDIR" "$MPLCONFIGDIR" "$XDG_CACHE_HOME" "$CUDA_CACHE_PATH" "$TORCH_HOME" "$HF_HOME"
export L9_TAG=${L9_TAG:-l9_20261207}
export L9_T0=${L9_T0:-$(cat /home/ubuntu/yunpan/RSI-STAR/artifacts/tz90_20261129/scripts/l9_state/T0 2>/dev/null || echo 1796711993)}
export L9_RS=/home/ubuntu/yunpan/RSI-STAR
export L9_STATE=$L9_RS/artifacts/tz90_20261129/scripts/l9_state
export L9_STOP=$L9_STATE/STOP
export L9_S=$L9_RS/artifacts/protoss95_glm_20261125
export L9_TZ=$L9_RS/artifacts/tz90_20261129
export PYTHONPATH=$L9_S:$L9_RS
export SC2PY=$L9_RS/SMAC_skills/sc2_skill_adapter/.venv/bin/python
export TRAINPY=$L9_RS/.venv-coevolution/bin/python
l9_elapsed() { echo $(( $(date +%s) - L9_T0 )); }
l9_hhmm() { printf '%d:%02d' $(( $(l9_elapsed) / 3600 )) $(( $(l9_elapsed) % 3600 / 60 )); }
l9_sc2() { ls -l /proc/[0-9]*/exe 2>/dev/null | grep -c 'SC2_x64'; }
l9_free_data_mb() { df -BM --output=avail /home/ubuntu/yunpan | tail -1 | tr -dc '0-9'; }
l9_free_root_mb() { df -BM --output=avail / | tail -1 | tr -dc '0-9'; }
