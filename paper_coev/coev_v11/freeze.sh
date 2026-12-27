#!/bin/bash
set -euo pipefail
source paper_coev/coev_v11/env.sh
D=paper_coev/coev_v11
X=paper_coev/runs/bicoskill_v10_1m_s3100
test ! -e "$O/study.sha256"
test ! -e "$O/calls"
test ! -e "$O/test_lock.json"
sha256sum --check --quiet "$X/base.sha256" "$X/study.sha256"
test "$(cat "$O/smoke0.exit")" = 0
test "$(cat "$O/smoke1.exit")" = 0
"$P" -Bu -m unittest -v paper_coev.coev_v11.test_v11 >"$O/validation.log" 2>&1
cat "$X/base.sha256" > "$O/base.sha256"
sha256sum paper_coev/coev_v10/*.py "$X/seeds"/s*/stage1_kbase/{bc_init/bc_receipt,s1a_atomic/receipt,s1b_coop/receipt}.json "$X/seeds"/s*/stage1_kbase/s1b_coop/*.pt >> "$O/base.sha256"
sha256sum "$D"/*.py "$D"/*.sh "$O"/{METHOD.md,splits.json,validation.log,base.sha256} "$O"/panels/*.json "$O"/preflight/{trial1_0/trained.json,trial1_1/passed.json,model/accepted.json} > "$O/study.pending"
mv "$O/study.pending" "$O/study.sha256"
"$P" -Bu -c 'from paper_coev.coev_v11.main import locked; locked(); print("sealed protocol")'
