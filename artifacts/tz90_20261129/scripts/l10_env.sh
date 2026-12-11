# Work order #L-10 shared environment: the iron-rule block, verbatim in effect. Sourced by every L-10 launcher.
export PYTHONDONTWRITEBYTECODE=1
export TMPDIR=/home/ubuntu/yunpan/RSI-STAR/.tmp_l10
export MPLCONFIGDIR=/home/ubuntu/yunpan/RSI-STAR/.cache_l10/mpl
export XDG_CACHE_HOME=/home/ubuntu/yunpan/RSI-STAR/.cache_l10/xdg
export CUDA_CACHE_PATH=/home/ubuntu/yunpan/RSI-STAR/.cache_l10/cuda
export TORCH_HOME=/home/ubuntu/yunpan/RSI-STAR/.cache_l10/torch
export HF_HOME=/home/ubuntu/yunpan/RSI-STAR/.cache_l10/hf
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
unset http_proxy https_proxy HTTP_PROXY HTTPS_PROXY all_proxy ALL_PROXY
mkdir -p "$TMPDIR" "$MPLCONFIGDIR" "$XDG_CACHE_HOME" "$CUDA_CACHE_PATH" "$TORCH_HOME" "$HF_HOME"
export L10_TAG=${L10_TAG:-l10_20261208}
export L10_T0=${L10_T0:-$(cat /home/ubuntu/yunpan/RSI-STAR/artifacts/tz90_20261129/scripts/l10_state/T0 2>/dev/null || date +%s)}
export L10_RS=/home/ubuntu/yunpan/RSI-STAR
export L10_STATE=$L10_RS/artifacts/tz90_20261129/scripts/l10_state
export L10_STOP=$L10_STATE/STOP
export L10_S=$L10_RS/artifacts/protoss95_glm_20261125
export L10_TZ=$L10_RS/artifacts/tz90_20261129
export PYTHONPATH=$L10_S:$L10_RS
export SC2PY=$L10_RS/SMAC_skills/sc2_skill_adapter/.venv/bin/python
export TRAINPY=$L10_RS/.venv-coevolution/bin/python
l10_elapsed() { echo $(( $(date +%s) - L10_T0 )); }
l10_hhmm() { printf '%d:%02d' $(( $(l10_elapsed) / 3600 )) $(( $(l10_elapsed) % 3600 / 60 )); }
l10_sc2() { ls -l /proc/[0-9]*/exe 2>/dev/null | grep -c 'SC2_x64'; }
l10_free_data_mb() { df -BM --output=avail /home/ubuntu/yunpan | tail -1 | tr -dc '0-9'; }
l10_free_root_mb() { df -BM --output=avail / | tail -1 | tr -dc '0-9'; }
