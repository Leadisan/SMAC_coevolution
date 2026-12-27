#!/bin/bash
set -euo pipefail
source paper_coev/coev_v11/env.sh
W=paper_coev/reviews/20261219_v11_main
exec 8>"$O/main.lock"
flock -n 8 || exit 9
exec >> "$O/main.log" 2>&1
echo $$ >"$O/main.pid"
echo running > "$O/main.exit"
date -Is
"$P" -Bu -m paper_coev.coev_v11.progress --watch &
watcher=$!
finish_status(){
    local code=$?
    echo "$code" >"$O/main.exit"
    kill "$watcher" 2>/dev/null || true
    wait "$watcher" 2>/dev/null || true
    "$P" -Bu -m paper_coev.coev_v11.progress
    date -Is
}
trap finish_status EXIT
sha256sum --check --quiet "$W/erratum.sha256" "$O/base.sha256" "$O/study.sha256"
if [ ! -f "$O/test_lock.json" ]; then
    "$P" -Bu -c "import sys;sys.path.insert(0,'$W');from seal_v11 import seal;print('V11 path erratum. Full audit and seal',len(seal()['jobs']))"
fi
"$P" -Bu -m paper_coev.coev_v11.main
"$P" -Bu "$W/report_v11.py"
