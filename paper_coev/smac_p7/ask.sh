set -eu
source paper_coev/smac_p7/env.sh
export http_proxy=http://127.0.0.1:7897 https_proxy=http://127.0.0.1:7897 HTTP_PROXY=http://127.0.0.1:7897 HTTPS_PROXY=http://127.0.0.1:7897
"$Q" -Bu "$S/coach.py" > "$Z/logs/coach.log" 2>&1
echo 0 > "$Z/logs/coach.exit"
