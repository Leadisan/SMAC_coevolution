#!/bin/bash
set -euo pipefail
source paper_coev/coev_v10/env.sh
D=$O/seeds/s$1
mkdir -p "$D"
exec 9>"$D/stage1.lock"
flock -n 9 || exit 9
exec >>"$D/stage1.log" 2>&1
trap 'echo $? >"$D/stage1.exit"' EXIT
echo running >"$D/stage1.exit"
date -Is
echo $$ >"$D/stage1.pid"
sha256sum --check --quiet "$O/base.sha256"
"$P" -Bu -m paper_coev.coev_v10.base "$@"
date -Is
