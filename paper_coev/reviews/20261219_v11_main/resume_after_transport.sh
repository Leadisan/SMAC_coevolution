#!/bin/bash
# Serial recovery for the interrupted V11 inference batch. Do not re-register, change any method or rerun committed work.
set -euo pipefail
source paper_coev/coev_v11/env.sh
W=paper_coev/reviews/20261219_v11_main
exec >> "$W/resume.log" 2>&1
exec 9>"$W/resume.lock"
flock -n 9 || exit 9
date -Is
echo "Waiting for original scheduler to release the worker pool"
flock "$O/main.lock" true
for attempt in 1 2 3;do
    code=$(cat "$O/main.exit")
    if [ "$code" = 0 ];then break;fi
    test "$code" = 1
    test ! -f "$O/test_lock.json"
    # Fail closed if the actual exception is anything but transport in this exact series.
    "$P" -B - "$O" <<'PY'
from pathlib import Path
import sys,json,re
d=Path(sys.argv[1])
tail=(d/'main.log').read_text().splitlines()
last=next(s for s in reversed(tail) if s.startswith(('RuntimeError:', 'ValueError:', 'AssertionError:', 'OSError:', 'TypeError:', 'KeyError:')))
m=re.fullmatch('RuntimeError: No validated inference for ([a-z0-9_]+); no fallback',last)
assert m,last
f=d/'calls'/m[1]
failed=sorted(f.glob('attempt_*/rejection.json'),key=lambda p:p.stat().st_mtime_ns)[-6:]
assert len(failed)==6 and all('routing discovery failed' in (x.parent/'events.jsonl').read_text() or 'Reconnecting...' in (x.parent/'events.jsonl').read_text() for x in failed)
print('confirmed routing failure',m[1],flush=True)
PY
    sha256sum --check --quiet "$O/study.sha256" "$O/base.sha256"
    date -Is
    echo "Resuming frozen scheduler after transport failure, attempt $attempt"
    bash paper_coev/coev_v11/main.sh || code=$?
    if [ "$(cat "$O/main.exit")" = 0 ]; then break;fi
    sleep 30
done
test "$(cat "$O/main.exit")" = 0
# An earlier audit watcher may still be waiting. Never start two independent checks in parallel.
while tmux has-session -t '=bicoskill-v11-review' 2>/dev/null;do sleep 10;done
if [ ! -s "$W/rechecked.json" ];then "$P" -Bu "$W/audit.py";fi
"$P" -Bu "$W/explain.py"
date -Is
