set -eu
source paper_coev/smac_p6/env.sh
until test -e "$Z/logs/train.exit" && [[ "$(cat "$Z/logs/train.exit")" == 0 ]];do sleep 8;done
until test -e "$Z/logs/coach.exit";do sleep 3;done
"$Q" -Bu "$S/audit.py" > "$Z/logs/audit.log" 2>&1
bash "$S/four.sh" blind
"$Q" -Bu "$S/score.py" > "$Z/logs/score.log" 2>&1
echo 0 > "$Z/logs/final.exit"
