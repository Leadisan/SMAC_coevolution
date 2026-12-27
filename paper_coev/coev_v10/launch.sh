#!/bin/bash
set -euo pipefail
source paper_coev/coev_v10/env.sh
exec 9>"$O/launch.lock"
flock -n 9 || exit 9
exec >>"$O/launch.log" 2>&1
trap 'echo $? >"$O/launch.exit"' EXIT
echo running >"$O/launch.exit"
date -Is
sha256sum --check --quiet "$O/base.sha256"
"$P" -Bu -m paper_coev.coev_v10.launch
date -Is
