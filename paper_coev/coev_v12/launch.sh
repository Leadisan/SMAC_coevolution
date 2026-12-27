#!/bin/bash
# Serial handoff, including V11's scheduled transport recovery. No peeking at its outcomes.
set -euo pipefail
source paper_coev/coev_v12/env.sh
D=paper_coev/coev_v12
Y=paper_coev/runs/bicoskill_v11_1m_s4100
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
echo "V12 queued; waiting for V11 to finish its full experiment, including transport retries."
while ! [ "$(cat "$Y/main.exit")" = 0 ] || ! [ -s "$Y/tests_complete.json" ] || ! [ -s "$Y/results.json" ];do
    sleep 15
done
# Never take the lock while the original run is waiting to resume.
exec 7<"$Y/main.lock"
flock -s 7
test "$(cat "$Y/main.exit")" = 0
date -Is
echo 'V11 released worker pool'
sha256sum --quiet --check "$O/queue.sha256" "$Y/base.sha256" "$Y/study.sha256"
nvidia-smi --query-gpu=index,name,memory.free --format=csv
if ! [ -s "$O/study.sha256" ];then
    echo 'Running isolated native and GPU fixtures'
    touch "$O/smoke0.log"
    "$P" -Bu -m paper_coev.coev_v12.progress
    smoke(){
        local id="$1"
        if [ -f "$O/smoke$id.exit" ] && [ "$(cat "$O/smoke$id.exit")" = 0 ];then return 0;fi
        local code=0
        "$P" -Bu -m paper_coev.coev_v12.preflight "trial1_$id" "$id" >> "$O/smoke$id.log" 2>&1 || code=$?
        echo "$code" > "$O/smoke$id.exit"
        return "$code"
    }
    smoke 0 & first=$!
    smoke 1 & second=$!
    a=0
    b=0
    wait "$first" || a=$?
    wait "$second" || b=$?
    test "$a" = 0 && test "$b" = 0 || exit 2
    bash "$D/freeze.sh"
fi
date -Is
echo 'Starting four-device V12'
bash "$D/main.sh"
test -s "$O/results.json"
test -s "$O/V12_REPORT.md"
