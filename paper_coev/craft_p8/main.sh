set -euo pipefail
source paper_coev/craft_p8/env.sh
for label in warm coach main;do sha256sum -c --quiet "$W/$label.sha256";done
test ! -e "$W/sealed.json"
rc=0
bash "$V/four.sh" main queue7.py || rc=1
echo $rc > "$W/logs/main.exit"
exit $rc
