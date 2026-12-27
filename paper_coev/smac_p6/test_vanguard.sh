set -eu
source paper_coev/smac_p6/env.sh
until test -e "$Z/logs/extra.exit";do sleep 7;done
sha256sum -c "$Z/vanguard.sha256" >/dev/null
bash "$S/four.sh" vanguard
"$Q" -Bu "$S/vanguard.py" score
echo 0 > "$Z/logs/vanguard_score.exit"
