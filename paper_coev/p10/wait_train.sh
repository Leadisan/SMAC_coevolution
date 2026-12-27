set -eu
source paper_coev/p10/env.sh
until test -e "$R/logs/dev.exit";do sleep 5;done
test "$(cat "$R/logs/dev.exit")" = 0
test ! -e "$R/sealed.json"
bash "$F/run.sh" train
