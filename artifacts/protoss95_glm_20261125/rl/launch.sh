#!/bin/bash
# Start the rollout workers (restart on crash) and the trainer. Usage: launch.sh <workers> <max updates>
cd "$(dirname "$0")/../trials" && source sc2env.sh
for w in $(seq 1 "$1"); do
  nohup bash -c "while true; do $PY ../rl/worker.py $w 4 4.2 >> ../rl/workers/w$w.log 2>&1; sleep 3; done" > /dev/null 2>&1 &
done
nohup /home/ubuntu/yunpan/RSI-STAR/.venv-coevolution/bin/python ../rl/train.py "$2" > ../rl/train.out 2>&1 &
echo "started $1 workers and the trainer"
