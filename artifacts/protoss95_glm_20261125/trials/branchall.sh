#!/bin/bash
# play.sh <splits> <arms> <workers> <first> <last>: rerun until every game is complete (the frozen runner does not retry SC2 startup failures)
cd "$(dirname "$0")" && source sc2env.sh
for attempt in 1 2 3 4 5; do
  $PY branchrun.py "$1" "$2" "$3" "$4" "$5" ${6:-} 2>&1 | grep -i -E "^pending|Traceback|Error" | grep -v "^pending 0" | head -6
  left=$($PY - "$1" "$2" "$4" "$5" <<'PY'
import sys
from pathlib import Path
splits,arms,lo,hi=sys.argv[1].split(','),sys.argv[2].split(','),int(sys.argv[3]),int(sys.argv[4])
left=0
for s in splits:
    n=min(hi,len(__import__('json').loads((Path('manifests')/(s+'.json')).read_text())['episodes']))
    for a in arms:
        for i in range(lo,n+1):
            if not (Path('games')/s/a/f'{i:03d}'/'complete.json').is_file():left+=1
print(left)
PY
)
  [ "$left" = "0" ] && break
  sleep 5
done
echo "incomplete: $left"
