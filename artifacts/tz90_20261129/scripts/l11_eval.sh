#!/bin/bash
# Work order #L-11: one arm on one split through the existing run_eval.py (warm engine, --trace, paired to t_v2_conf_nofm).
#   l11_eval.sh TAG SPLIT COUNT WORKERS ARM
# run_eval.py reuses every result.json it finds under runs/<split>/<TAG>/, so the wrapper refuses a directory that holds
# results of another deployment or from before this work order (iron rule 3); a directory of this work order holding the
# very same arm is simply resumed. After the run every index must have result.json + trace.json.gz and run_eval's own
# summary must show the full count with a non-empty pairing.
set -u
L11=/home/ubuntu/yunpan/RSI-STAR/artifacts/tz90_20261129/scripts
source $L11/l11_env.sh
TAG=$1; SPLIT=$2; COUNT=$3; WORKERS=$4; ARM=$5
cd $L11_TZ
OUT=runs/$SPLIT/$TAG
if [ -e "$OUT" ]; then
  bad=$($SC2PY - "$OUT" "$ARM" "$L11_T0" <<'PY'
import glob, json, os, sys
out, arm, t0 = sys.argv[1], sys.argv[2], int(sys.argv[3])
bad = 0
for p in glob.glob(out + '/[0-9][0-9][0-9][0-9]/result.json'):
    if json.load(open(p)).get('arm') != arm or os.path.getmtime(p) < t0:
        bad += 1
print(bad)
PY
)
  if [ "$bad" != "0" ]; then echo "REFUSED: $OUT already holds $bad result(s) of another deployment or from before this work order; use a new --out-tag"; exit 3; fi
  echo "resuming $OUT: $(ls -d $OUT/[0-9]* 2>/dev/null | wc -l) episode directories of this work order"
fi
echo "=== $TAG $SPLIT count=$COUNT workers=$WORKERS arm='$ARM' start $(date +%T) SC2=$(l11_sc2) free_root_MB=$(l11_free_root_mb)"
$SC2PY run_eval.py --race terran --split $SPLIT --arm "$ARM" --compare-to t_v2_conf_nofm --start 0 --count $COUNT --workers $WORKERS --trace --out-tag $TAG 2>&1 \
  | grep -E "^SUMMARY|^\[|Traceback|Error|REFUSED|PROBLEM|chunk done" | grep -v "chunk done" | cut -c1-420
code=${PIPESTATUS[0]}
echo "=== $TAG $SPLIT exit=$code $(date +%T)"
[ $code -eq 0 ] || exit $code
$SC2PY - "$OUT" "$COUNT" "$ARM" <<'PY'
import json, sys
from pathlib import Path
out, count, arm = Path(sys.argv[1]), int(sys.argv[2]), sys.argv[3]
problems = ['%04d: result.json missing' % i for i in range(count) if not (out / ('%04d' % i) / 'result.json').is_file()]
problems += ['%04d: trace.json.gz missing' % i for i in range(count) if not (out / ('%04d' % i) / 'trace.json.gz').is_file()]
problems += ['%04d: arm is %r' % (i, json.loads((out / ('%04d' % i) / 'result.json').read_text()).get('arm')) for i in range(count)
             if (out / ('%04d' % i) / 'result.json').is_file() and json.loads((out / ('%04d' % i) / 'result.json').read_text()).get('arm') != arm]
summary = json.loads((out / 'summary.json').read_text()) if (out / 'summary.json').is_file() else {}
if summary.get('n') != count:
    problems.append('summary n=%r' % summary.get('n'))
if summary.get('paired') is None:
    problems.append('run_eval produced no pairing against t_v2_conf_nofm')
print(json.dumps(dict(tag=out.name, n=summary.get('n'), wins=summary.get('wins'), paired=summary.get('paired'), elapsed_sec=summary.get('elapsed_sec'))))
for line in problems[:10]:
    print('  PROBLEM ' + line)
sys.exit(0 if not problems else 1)
PY
