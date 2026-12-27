#!/bin/bash
# V12 is complete. Hold its shared lock during the next study.
set -euo pipefail
source paper_coev/coev_v13/env.sh
D=paper_coev/coev_v13
Y=paper_coev/runs/bicoskill_v12_1m_s5100
exec 9>"$O/launch.lock"
flock -n 9 || exit 9
exec >> "$O/launch.log" 2>&1
date -Is
echo $$ >"$O/launch.pid"
finish_launch(){
    local code=$?
    echo "$code" > "$O/launch.exit"
    date -Is
}
trap finish_launch EXIT
echo running > "$O/launch.exit"
test ! -e "$O/tests_complete.json"
sha256sum --quiet --check "$O/queue.sha256"
echo "Verifying V12 completion and V13 fixtures"
while ! [ "$(cat "$Y/main.exit")" = 0 ] || ! [ -s "$Y/tests_complete.json" ] || ! [ -s "$Y/results.json" ];do
    sleep 15
done
# Never take the lock while the original run is waiting to resume.
exec 7<"$Y/main.lock"
flock -s 7
test "$(cat "$Y/main.exit")" = 0
date -Is
echo 'V12 released worker pool'
sha256sum --quiet --check "$O/queue.sha256" "$Y/base.sha256" "$Y/study.sha256"
nvidia-smi --query-gpu=index,name,memory.free --format=csv
if ! [ -s "$O/study.sha256" ];then
    echo 'Waiting for both isolated native fixtures'
    touch "$O/native0.log"
    "$P" -Bu -m paper_coev.coev_v13.progress
    while [ ! -f "$O/native0.exit" ] || [ ! -f "$O/native1.exit" ]; do sleep 5; done
    test "$(cat "$O/native0.exit")" = 0 && test "$(cat "$O/native1.exit")" = 0 || exit 2
    bash "$D/freeze.sh"
fi
date -Is
echo 'Starting four-device V13'
bash "$D/main.sh"
test -s "$O/results.json"
test -s "$O/V13_REPORT.md"
