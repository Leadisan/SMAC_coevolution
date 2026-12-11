#!/bin/bash
# Work order #L-8, task A1: two earlier checkpoints on nat1 games 1..1000, one after the other, each exactly once.
# Same command line as L-7's nat1_g22_neural (greedy, combat_after_muster), 20 processes, paired with frozen G.
cd "$(dirname "$0")/.."
source /home/ubuntu/yunpan/RSI-STAR/artifacts/tz90_20261129/scripts/l8_env.sh
M=$PWD/trials/manifests/nat1.json
run() {
  local name=$1 W=$2
  echo "=== $name start $(date +%T) elapsed=$(l8_hhmm) SC2=$(l8_sc2) free_data_GB=$(l8_free_data) free_root_MB=$(l8_free_root)"
  if [ -f "$L8_STOP" ]; then echo "=== $name NOT STARTED: $L8_STOP"; return 0; fi
  if [ "$(l8_free_data)" -lt 30 ] || [ "$(l8_free_root)" -lt 1500 ]; then touch "$L8_STOP"; echo "=== $name NOT STARTED: disk guard"; return 0; fi
  $SC2PY trials/l7_slices.py run --root rl_v3/runs/r0_nat1/$name --first 0 --count 1000 --workers 20 --python $SC2PY \
      --template "-m rl_v3.rollout --output {output} --weights $W --mode combat_after_muster --greedy --manifest $M --start {first} --count {count} --group-size 1 --sample-seed 172" \
      --manifest "$M" --reference trials/games/nat1/k_kiteafter > trials/logs/l8_a1_$name.log 2>&1
  echo "=== $name exit=$? $(date +%T) elapsed=$(l8_hhmm) free_data_GB=$(l8_free_data) free_root_MB=$(l8_free_root): $(grep -E 'slices complete|PROBLEM' trials/logs/l8_a1_$name.log | tr '\n' ' ' | cut -c1-240)"
}
run bc_dagger1 rl_v3/runs/bc_s3_dagger1/model_best.npz
run ppo_g10 rl_v3/runs/ppo_s3/g10/model.npz
echo "chain done $(date +%T)"
