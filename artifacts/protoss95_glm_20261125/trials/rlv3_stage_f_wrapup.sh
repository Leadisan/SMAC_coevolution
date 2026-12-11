#!/bin/bash
# Wrap-up of Stage F: greedy games of the best tracked checkpoint and of the last one on sh1 0..599, one after the other.
cd "$(dirname "$0")/.."
PY=/home/ubuntu/yunpan/RSI-STAR/SMAC_skills/sc2_skill_adapter/.venv/bin/python
export TMPDIR=/home/ubuntu/yunpan/RSI-STAR/.tmp_rlv3 PYTHONDONTWRITEBYTECODE=1
unset http_proxy https_proxy HTTP_PROXY HTTPS_PROXY all_proxy ALL_PROXY
$PY trials/rlv3_stage_f.py sh1 --weights rl_v3/runs/ppo_s3_f/g14/model.npz --output rl_v3/runs/ppo_s3_f/wrapup/sh1_best_g14
echo "sh1_best_g14 exit=$?"
$PY trials/rlv3_stage_f.py sh1 --weights rl_v3/runs/ppo_s3_f/g22/model.npz --output rl_v3/runs/ppo_s3_f/wrapup/sh1_g22
echo "sh1_g22 exit=$?"
