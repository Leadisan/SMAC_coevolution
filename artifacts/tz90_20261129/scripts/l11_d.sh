#!/bin/bash
# Work order #L-11, phase D: the one-shot confirmation on t_val (600 games), only if a winner was frozen on the development set.
#   l11_d.sh base        the acting baseline t_v2_conf_nofm on t_val (tag t_v2_conf_nofm)
#   l11_d.sh winner      the frozen BEST_T_V3 on t_val (tag l11_frozen_winner)
#   l11_d.sh incumbent   the old frozen incumbent on t_val (tag incumbent)
# Without a frozen winner every target is skipped and t_val is not touched.
set -u
L11=/home/ubuntu/yunpan/RSI-STAR/artifacts/tz90_20261129/scripts
source $L11/l11_env.sh
W=$($SC2PY -c "import json; w=json.load(open('$L11_STATE/frozen_winner.json')); print(w['winner']['arm'] if w.get('winner') else '')" 2>/dev/null)
if [ -z "$W" ]; then echo "SKIPPED $1: no frozen winner on the development set; t_val is not touched"; exit 0; fi
case "$1" in
  base)      exec bash $L11/l11_eval.sh t_v2_conf_nofm t_val 600 20 't_v2:medfix=conflict_only,spreadfix=intercept,fm=off' ;;
  winner)    exec bash $L11/l11_eval.sh l11_frozen_winner t_val 600 20 "$W" ;;
  incumbent) exec bash $L11/l11_eval.sh incumbent t_val 600 20 'incumbent' ;;
  *) echo "unknown target $1"; exit 2 ;;
esac
