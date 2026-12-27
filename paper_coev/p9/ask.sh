set -eu
source paper_coev/p9/env.sh smac
sha256sum -c --quiet "$W/base.sha256"
sha256sum -c --quiet "$W/planner.sha256"
export http_proxy=http://127.0.0.1:7897 https_proxy=http://127.0.0.1:7897 HTTP_PROXY=http://127.0.0.1:7897 HTTPS_PROXY=http://127.0.0.1:7897
"$Q" -Bu "$V/plan.py" >> "$W/logs/plan.log" 2>&1
