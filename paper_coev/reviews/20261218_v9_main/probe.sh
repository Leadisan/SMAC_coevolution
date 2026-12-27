#!/bin/bash
set -eu
source paper_coev/coev_v10/env.sh
A=paper_coev/reviews/20261218_v9_main
mkdir -p "$A/before_joint"
exec >> "$A/before_joint/log" 2>&1
trap 'echo $? > "$A/before_joint/exit"' EXIT
echo running > "$A/before_joint/exit"
pids=()
for g in 0 1 2 3; do
   "$P" -Bu "$A/probe_before_joint.py" "$g" &
   pids+=("$!")
   sleep 1
done
status=0
for p in "${pids[@]}"; do wait "$p" || status=1; done
test "$status" = 0
"$P" -Bu "$A/probe_before_joint.py"
