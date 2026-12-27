#!/bin/bash
set -euo pipefail
source paper_coev/coev_v10/env.sh
Z=paper_coev/reviews/20261218_v10_main
exec >> "$Z/interaction.log" 2>&1
date -Is
while [ ! -s "$Z/rechecked.json" ]; do
    if [ "$(cat "$O/main.exit")" != running ] && [ "$(cat "$O/main.exit")" != 0 ]; then exit 1;fi
    if [ "$(cat "$O/main.exit")" = 0 ] && grep -q Traceback "$Z/watch.log";then exit 2;fi
    sleep 20
done
"$P" -Bu "$Z/interaction.py"
date -Is
