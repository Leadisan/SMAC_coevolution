# Work order #L-11 shared environment: the iron-rule block, verbatim in effect. Sourced by every L-11 launcher.
export PYTHONDONTWRITEBYTECODE=1
export TMPDIR=/home/ubuntu/yunpan/RSI-STAR/.tmp_l11
export MPLCONFIGDIR=/home/ubuntu/yunpan/RSI-STAR/.cache_l11/mpl
export XDG_CACHE_HOME=/home/ubuntu/yunpan/RSI-STAR/.cache_l11/xdg
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
unset http_proxy https_proxy HTTP_PROXY HTTPS_PROXY all_proxy ALL_PROXY
mkdir -p "$TMPDIR" "$MPLCONFIGDIR" "$XDG_CACHE_HOME"
export L11_TAG=${L11_TAG:-l11_20261208}
export L11_T0=${L11_T0:-$(cat /home/ubuntu/yunpan/RSI-STAR/artifacts/tz90_20261129/scripts/l11_state/T0 2>/dev/null || date +%s)}
export L11_RS=/home/ubuntu/yunpan/RSI-STAR
export L11_STATE=$L11_RS/artifacts/tz90_20261129/scripts/l11_state
export L11_STOP=$L11_STATE/STOP
export L11_S=$L11_RS/artifacts/protoss95_glm_20261125
export L11_TZ=$L11_RS/artifacts/tz90_20261129
export PYTHONPATH=$L11_S:$L11_RS
export SC2PY=$L11_RS/SMAC_skills/sc2_skill_adapter/.venv/bin/python
export TRAINPY=$L11_RS/.venv-coevolution/bin/python
l11_elapsed() { echo $(( $(date +%s) - L11_T0 )); }
l11_hhmm() { printf '%d:%02d' $(( $(l11_elapsed) / 3600 )) $(( $(l11_elapsed) % 3600 / 60 )); }
l11_sc2() { ls -l /proc/[0-9]*/exe 2>/dev/null | grep -c 'SC2_x64'; }
l11_free_data_mb() { df -BM --output=avail /home/ubuntu/yunpan | tail -1 | tr -dc '0-9'; }
l11_free_root_mb() { df -BM --output=avail / | tail -1 | tr -dc '0-9'; }
