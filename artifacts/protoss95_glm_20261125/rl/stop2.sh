#!/bin/bash
# Stop every worker, trainer and evaluation loop of the second version, and the game processes they started.
cd "$(dirname "$0")"
for p in $(pgrep -u ubuntu -f "rl/worker[2]\.py|rl/train[2]\.py|rl/autoeval[2]\.sh|while true; do RL_ARM="); do kill $p 2>/dev/null
done
sleep 3
for p in $(pgrep -u ubuntu -f "rl/worker[2]\.py|rl/train[2]\.py|rl/autoeval[2]\.sh"); do kill -9 $p 2>/dev/null
done
sleep 1
echo "left: $(ps -u ubuntu -o cmd | grep -c 'rl/worker[2]\|rl/train[2]\|rl/autoeval[2]') training processes"
