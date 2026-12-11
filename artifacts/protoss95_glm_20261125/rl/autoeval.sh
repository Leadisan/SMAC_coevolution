#!/bin/bash
# Every 15 minutes: greedy evaluation of the current weights on a fixed panel, appended to rl/eval_log.txt
cd "$(dirname "$0")"
while true; do
  u=$(tail -1 train_log.jsonl 2>/dev/null | python3 -c "import sys,json; print(json.loads(sys.stdin.read())['update'])" 2>/dev/null)
  [ -z "$u" ] && { sleep 60; continue; }
  cp weights/current.npz "weights/auto_$u.npz"
  ./eval.sh "auto_$u" "dev1" 200 8 2>&1 | grep "^EVAL" >> eval_log.txt
  rm -f "weights/auto_$u.npz"
  sleep 900
done
