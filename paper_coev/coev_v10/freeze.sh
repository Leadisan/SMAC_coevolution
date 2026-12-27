#!/bin/bash
set -euo pipefail
source paper_coev/coev_v10/env.sh
D=paper_coev/coev_v10
test ! -e "$O/study.sha256"
test ! -e "$O/test_lock.json"
test ! -e "$O/calls"
sha256sum --check --quiet "$O/base.sha256"
"$P" -Bu -m unittest -v paper_coev.coev_v10.test_v10 paper_coev.coev_v10.test_pipeline >"$O/validation.log" 2>&1
sha256sum "$D"/*.py "$D"/*.sh "$O"/{BASE.md,METHOD.md,base.sha256,splits.json,historical.json,v8_complete.json,validation.log} "$O"/panels/*.json "$O"/preflight/{abi1/passed.json,ppo1_0/check.json,ppo1_1/check.json,model/accepted.json,rehearse_0/trained.json,rehearse_1/trained.json} >"$O/study.pending"
mv "$O/study.pending" "$O/study.sha256"
sha256sum --check --quiet "$O/study.sha256"
"$P" -Bu -c 'from paper_coev.coev_v10.main import locked; locked();print("checked")'
