set -euo pipefail
source paper_coev/smac_p13/env.sh
for k in play train coach; do
  until test -e "$Z/logs/$k.exit"; do sleep 6; done
  test "$(cat "$Z/logs/$k.exit")" = 0
done
"$Q" -Bu "$S/audit.py" > "$Z/logs/audit.log" 2>&1
bash "$S/lanes.sh" blind 6
"$Q" -Bu "$S/score.py" > "$Z/logs/score.log" 2>&1
echo 0 > "$Z/logs/final.exit"
