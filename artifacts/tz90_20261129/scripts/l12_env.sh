# Work order #L-12 shared environment: the iron-rule block, verbatim in effect. Sourced by every L-12 launcher.
export PYTHONDONTWRITEBYTECODE=1
export TMPDIR=/home/ubuntu/yunpan/RSI-STAR/.tmp_l12
export MPLCONFIGDIR=/home/ubuntu/yunpan/RSI-STAR/.cache_l12/mpl
export XDG_CACHE_HOME=/home/ubuntu/yunpan/RSI-STAR/.cache_l12/xdg
export CUDA_CACHE_PATH=/home/ubuntu/yunpan/RSI-STAR/.cache_l12/cuda
export TORCH_HOME=/home/ubuntu/yunpan/RSI-STAR/.cache_l12/torch
export HF_HOME=/home/ubuntu/yunpan/RSI-STAR/.cache_l12/hf
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
unset http_proxy https_proxy HTTP_PROXY HTTPS_PROXY all_proxy ALL_PROXY
mkdir -p "$TMPDIR" "$MPLCONFIGDIR" "$XDG_CACHE_HOME" "$CUDA_CACHE_PATH" "$TORCH_HOME" "$HF_HOME"
export L12_TAG=${L12_TAG:-l12_20261208}
export L12_T0=${L12_T0:-$(cat /home/ubuntu/yunpan/RSI-STAR/artifacts/tz90_20261129/scripts/l12_state/T0 2>/dev/null || date +%s)}
export L12_RS=/home/ubuntu/yunpan/RSI-STAR
export L12_STATE=$L12_RS/artifacts/tz90_20261129/scripts/l12_state
export L12_STOP=$L12_STATE/STOP
export L12_S=$L12_RS/artifacts/protoss95_glm_20261125
export L12_TZ=$L12_RS/artifacts/tz90_20261129
export PYTHONPATH=$L12_S:$L12_RS
export SC2PY=$L12_RS/SMAC_skills/sc2_skill_adapter/.venv/bin/python
export TRAINPY=$L12_RS/../miniconda3/envs/competition/bin/python
l12_elapsed() { echo $(( $(date +%s) - L12_T0 )); }
l12_hhmm() { printf '%d:%02d' $(( $(l12_elapsed) / 3600 )) $(( $(l12_elapsed) % 3600 / 60 )); }
l12_sc2() { ls -l /proc/[0-9]*/exe 2>/dev/null | grep -c 'SC2_x64'; }
l12_free_data_mb() { df -BM --output=avail /home/ubuntu/yunpan | tail -1 | tr -dc '0-9'; }
l12_free_root_mb() { df -BM --output=avail / | tail -1 | tr -dc '0-9'; }
