#!/bin/bash
set -euo pipefail
source paper_coev/coev_v12/env.sh
D=paper_coev/coev_v12
Y=paper_coev/runs/bicoskill_v11_1m_s4100
test ! -e "$O/study.sha256"
test ! -e "$O/calls"
test ! -e "$O/test_lock.json"
sha256sum --check --quiet "$Y/base.sha256" "$Y/study.sha256" "$O/queue.sha256"
test "$(cat "$O/smoke0.exit")" = 0
test "$(cat "$O/smoke1.exit")" = 0
"$P" -Bu -m unittest discover -s "$D" -t . -v >"$O/validation.log" 2>&1
cat "$Y/base.sha256" > "$O/base.sha256"
sha256sum paper_coev/coev_v11/{__init__,contracts,policy,common}.py >> "$O/base.sha256"
sha256sum "$D"/*.py "$D"/*.sh "$O"/{METHOD.md,splits.json,validation.log,base.sha256,queue.sha256} "$O"/panels/*.json "$O"/preflight/{trial1_0/trained.json,trial1_1/passed.json,model/accepted.json,schema_program/accepted.json} > "$O/study.pending"
mv "$O/study.pending" "$O/study.sha256"
"$P" -Bu -c 'from paper_coev.coev_v12.main import locked; locked(); print("sealed protocol")'
