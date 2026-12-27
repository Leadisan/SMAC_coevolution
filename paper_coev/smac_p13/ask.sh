set -eu
source paper_coev/smac_p13/env.sh
export http_proxy="${http_proxy:-http://127.0.0.1:17897}"
export https_proxy="${https_proxy:-http://127.0.0.1:17897}"
export HTTP_PROXY="${HTTP_PROXY:-$http_proxy}"
export HTTPS_PROXY="${HTTPS_PROXY:-$https_proxy}"
if "$Q" -Bu "$S/coach.py" > "$Z/logs/coach.log" 2>&1; then
  echo 0 > "$Z/logs/coach.exit"
else
  rc=$?
  echo "$rc" > "$Z/logs/coach.exit"
  exit "$rc"
fi
