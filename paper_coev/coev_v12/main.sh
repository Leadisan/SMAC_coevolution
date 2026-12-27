#!/bin/bash
set -euo pipefail
source paper_coev/coev_v12/env.sh
exec 8>"$O/main.lock"
flock -n 8 || exit 9
exec >> "$O/main.log" 2>&1
echo $$ >"$O/main.pid"
echo running > "$O/main.exit"
date -Is
"$P" -Bu -m paper_coev.coev_v12.progress --watch &
watcher=$!
finish_status(){
    local code=$?
    echo "$code" >"$O/main.exit"
    kill "$watcher" 2>/dev/null || true
    wait "$watcher" 2>/dev/null || true
    "$P" -Bu -m paper_coev.coev_v12.progress
    date -Is
}
trap finish_status EXIT
"$P" -Bu -m paper_coev.coev_v12.main
"$P" -Bu -m paper_coev.coev_v12.report
