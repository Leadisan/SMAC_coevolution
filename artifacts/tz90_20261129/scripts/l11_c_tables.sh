#!/bin/bash
# Work order #L-11, phase C: the diagnostic table of whichever arms l11_decide.py plan derived (none -> nothing to tabulate).
set -u
L11=/home/ubuntu/yunpan/RSI-STAR/artifacts/tz90_20261129/scripts
source $L11/l11_env.sh
ARMS=$($SC2PY -c "import json; d=json.load(open('$L11_STATE/phase_c.json')); print(' '.join('%s=%s' % (a['tag'], a['arm']) for a in d['arms']))")
if [ -z "$ARMS" ]; then echo "no phase-C arm was derived; nothing to tabulate"; echo "# 阶段 C：按规则没有需要加跑的组合臂" > $L11_STATE/parts/c_tables.md; echo '{"arms": [], "incomplete": []}' > $L11_STATE/parts/c_tables.json; exit 0; fi
exec $SC2PY $L11/l11_tables.py --out $L11_STATE/parts/c_tables.md --json $L11_STATE/parts/c_tables.json $ARMS
