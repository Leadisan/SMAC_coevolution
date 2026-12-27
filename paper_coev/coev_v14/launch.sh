#!/bin/bash
# Acquire the V13 worker pool only after the previous run is complete.
set -euo pipefail
source paper_coev/coev_v14/env.sh
Y=paper_coev/runs/bicoskill_v13_1m_s6100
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
test ! -e "$O/results.json"
sha256sum --quiet --check "$O/queue.sha256"
echo 'Waiting for V13 results and worker release'
while ! [ "$(cat "$Y/main.exit")" = 0 ] || ! [ -s "$Y/tests_complete.json" ] || ! [ -s "$Y/results.json" ];do
    sleep 15
done
exec 7<"$Y/main.lock"
flock -s 7
test "$(cat "$Y/main.exit")" = 0
date -Is
echo 'V13 released worker pool'
sha256sum --quiet --check "$O/queue.sha256" "$O/base.sha256" "$Y/study.sha256"
nvidia-smi --query-gpu=index,name,memory.free --format=csv
fixture(){
    local n="$1" code=0
    if [ -f "$O/native$n.exit" ] && [ "$(cat "$O/native$n.exit")" = 0 ];then return; fi
    "$P" -Bu -m paper_coev.coev_v14.preflight "trial2_$n" "$n" >>"$O/native$n.log" 2>&1 || code=$?
    echo "$code" >"$O/native$n.exit"
    return "$code"
}
if ! [ -s "$O/study.sha256" ];then
    echo 'Running native PPO, partner and parity fixtures'
    touch "$O/native0.log"
    "$P" -Bu -m paper_coev.coev_v14.progress
    fixture 0 &
    first=$!
    fixture 1 &
    second=$!
    a=0
    b=0
    wait "$first" || a=$?
    wait "$second" || b=$?
    test "$a" = 0 && test "$b" = 0 || exit 2
    sha256sum --check --quiet "$O/queue.sha256"
    cat "$O/queue.sha256" > "$O/study.pending"
    sha256sum "$O"/{queue.sha256,native0.exit,native1.exit,preflight/trial2_0/trained.json,preflight/trial2_1/passed.json} >> "$O/study.pending"
    mv "$O/study.pending" "$O/study.sha256"
fi
date -Is
echo 'Starting V14'
bash paper_coev/coev_v14/main.sh
test -s "$O/results.json" && test -s "$O/V14_REPORT.md"
