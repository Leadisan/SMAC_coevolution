#!/bin/bash
set -euo pipefail
source paper_coev/coev_v11/env.sh
W=paper_coev/reviews/20261219_v11_main
exec >>"$W/erratum.log" 2>&1
date -Is
sha256sum --check --quiet "$W/erratum.sha256"
bash "$W/main_v11.sh"
"$P" -Bu "$W/audit.py"
"$P" -Bu "$W/explain.py"
date -Is
