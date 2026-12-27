set -eu
source paper_coev/smac_p6/env.sh
until test -e "$Z/sealed.json";do sleep 8;done
sha256sum -c "$Z/replay.sha256" >/dev/null
bash "$S/four.sh" transfer
"$Q" -Bu "$S/recheck.py" seal
bash "$S/four.sh" recheck
until test -e "$Z/logs/final.exit";do sleep 4;done
"$Q" -Bu "$S/recheck.py" score
echo 0 > "$Z/logs/extra.exit"
