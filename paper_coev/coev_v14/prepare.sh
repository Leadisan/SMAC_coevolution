#!/bin/bash
# Lock the experimental choices before measuring any independent outcomes.
set -euo pipefail
source paper_coev/coev_v14/env.sh
D=paper_coev/coev_v14
Y=paper_coev/runs/bicoskill_v13_1m_s6100
test ! -e "$O/study.sha256" && test ! -e "$O/calls" || exit 1
test ! -e "$O/queue.sha256"
sha256sum --check --quiet "$Y/base.sha256" "$Y/study.sha256"
"$P" -Bu -m paper_coev.coev_v14.panels
"$P" -Bu -m unittest discover -s "$D" -t . -v >"$O/validation.log" 2>&1
tail -5 "$O/validation.log"
cat "$Y/base.sha256" > "$O/base.sha256"
sha256sum paper_coev/coev_v13/*.py >>"$O/base.sha256"
sha256sum "$D"/*.py "$D"/*.sh "$O"/{METHOD.md,splits.json,trees.json,validation.log,base.sha256} "$O"/panels/*.json "$O"/preflight/relations/{model,schema_program,pilot,select}/accepted.json > "$O/queue.pending"
mv "$O/queue.pending" "$O/queue.sha256"
"$P" -Bu -m paper_coev.coev_v14.progress
