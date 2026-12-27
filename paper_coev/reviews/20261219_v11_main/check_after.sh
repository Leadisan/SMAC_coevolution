#!/bin/bash
set -euo pipefail
source paper_coev/coev_v11/env.sh
W=paper_coev/reviews/20261219_v11_main
exec >>"$W/audit.log" 2>&1
date -Is
while test "$(cat "$O/main.exit")" = running;do sleep 45;done
test "$(cat "$O/main.exit")" = 0
"$P" -Bu "$W/audit.py"
date -Is
