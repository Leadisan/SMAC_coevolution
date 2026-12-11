# Work order #L-8 shared environment. Sourced by every L-8 launcher; nothing here writes to the root disk.
export L8_TAG=l8_20261206
export L8_T0=${L8_T0:-1796535960}           # 2026-12-06 13:46:00, start of work order #L-8; a later run passes its own start
export L8_STATE=/home/ubuntu/yunpan/RSI-STAR/artifacts/tz90_20261129/scripts/l8_state
export L8_STOP=$L8_STATE/STOP                # created by the watchdog or the time guard: no new arm may start
export L8_RS=/home/ubuntu/yunpan/RSI-STAR
export TMPDIR=$L8_RS/.tmp_l8
export TMP=$TMPDIR TEMP=$TMPDIR
export PYTHONPATH=$L8_RS/artifacts/protoss95_glm_20261125:$L8_RS
export PYTHONDONTWRITEBYTECODE=1
export MPLCONFIGDIR=$L8_RS/.tmp_l8/matplotlib
export XDG_CACHE_HOME=$L8_RS/.tmp_l8/cache
export CUDA_CACHE_PATH=$L8_RS/.tmp_l8/nv_compute_cache
export TORCH_HOME=$L8_RS/.tmp_l8/torch
export HF_HOME=$L8_RS/.tmp_l8/hf
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
unset http_proxy https_proxy HTTP_PROXY HTTPS_PROXY all_proxy ALL_PROXY
export SC2PY=$L8_RS/SMAC_skills/sc2_skill_adapter/.venv/bin/python
export TRAINPY=$L8_RS/.venv-coevolution/bin/python
export S=$L8_RS/artifacts/protoss95_glm_20261125
export TZ90=$L8_RS/artifacts/tz90_20261129
l8_now() { date +%s; }
l8_elapsed() { echo $(( $(date +%s) - L8_T0 )); }
l8_hhmm() { date -u -d "@$(( $(date +%s) - L8_T0 ))" +%H:%M:%S; }
l8_sc2() { ls -l /proc/[0-9]*/exe 2>/dev/null | grep -c 'SC2_x64'; }
l8_free_data() { df -BG --output=avail /home/ubuntu/yunpan | tail -1 | tr -dc '0-9'; }
l8_free_root() { df -BM --output=avail / | tail -1 | tr -dc '0-9'; }
