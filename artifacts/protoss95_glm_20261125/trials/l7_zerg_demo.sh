#!/bin/bash
# Work order #L-7, task 3: 4,000 Zerg expert games on z_train_8k positions 0..3999, 20 slices of 200, for BC.
cd "$(dirname "$0")/.."
PY=/home/ubuntu/yunpan/RSI-STAR/SMAC_skills/sc2_skill_adapter/.venv/bin/python
T=/home/ubuntu/yunpan/RSI-STAR/artifacts/tz90_20261129
export PYTHONPATH=/home/ubuntu/yunpan/RSI-STAR/artifacts/protoss95_glm_20261125:/home/ubuntu/yunpan/RSI-STAR
export TMPDIR=/home/ubuntu/yunpan/RSI-STAR/.tmp_rlv3 PYTHONDONTWRITEBYTECODE=1
unset http_proxy https_proxy HTTP_PROXY HTTPS_PROXY all_proxy ALL_PROXY
EXPERT='z_v1:base=clean,fm=on,fm_len=48,fm_moves=1,fm_thr=10.0'
echo "=== demo_4k start $(date +%T) SC2=$(ls -l /proc/[0-9]*/exe 2>/dev/null | grep -c SC2_x64) free=$(df -BG /home/ubuntu/yunpan | awk 'NR==2{print $4}')"
$PY trials/l7_slices.py run --root $T/zerg_rl/runs/demo_4k --first 0 --count 4000 --workers 20 --python $PY --episode-format '%05d_0' \
   --manifest $T/manifests/z_train_8k.json \
   --template "-m artifacts.tz90_20261129.zerg_rl.rollout --manifest $T/manifests/z_train_8k.json --mode expert --expert '$EXPERT' --start {first} --count {count} --purpose training --output {output}" \
   > trials/logs/l7_zerg_demo_4k.log 2>&1
echo "=== demo_4k exit=$? $(date +%T): $(grep -E 'slices complete|PROBLEM|SystemExit|positions still' trials/logs/l7_zerg_demo_4k.log | tr '\n' ' ' | cut -c1-240)"
echo "chain done $(date +%T)"
