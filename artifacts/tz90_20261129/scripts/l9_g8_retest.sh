#!/bin/bash
# Work order #L-9, phase B0: re-verify the G-8 acceptance suite without leaving a changed receipt or log behind.
# python -m rl_v4.test_g8 rewrites DELIVERY_G8.json and g8_logs/ when it passes, so: record every hash, back both up,
# run the suite, keep the regenerated evidence under l9_state/g8_retest/, then put the originals back and check that
# every byte is as it was. Exits non-zero when the suite fails or a single byte differs after the restore.
set -u
L9=/home/ubuntu/yunpan/RSI-STAR/artifacts/tz90_20261129/scripts
source $L9/l9_env.sh
RL=$L9_S/rl_v4
B=$L9_STATE/g8_retest
rm -rf $B; mkdir -p $B/backup $B/retest
( cd $RL && sha256sum DELIVERY_G8.json g8_logs/* ) > $B/before.sha256
cp -p $RL/DELIVERY_G8.json $B/backup/ && cp -rp $RL/g8_logs $B/backup/
echo "backup: $(wc -l < $B/before.sha256) files hashed"
cd $L9_S
started=$(date +%s)
env TMPDIR=$TMPDIR PYTHONDONTWRITEBYTECODE=1 OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MPLCONFIGDIR=$MPLCONFIGDIR XDG_CACHE_HOME=$XDG_CACHE_HOME \
    CUDA_CACHE_PATH=$CUDA_CACHE_PATH TORCH_HOME=$TORCH_HOME HF_HOME=$HF_HOME $TRAINPY -m rl_v4.test_g8 > $B/test_g8.out 2>&1
code=$?
echo "test_g8 exit=$code after $(( $(date +%s) - started )) s"
cp -p $RL/DELIVERY_G8.json $B/retest/DELIVERY_G8.retest.json 2>/dev/null; cp -rp $RL/g8_logs $B/retest/ 2>/dev/null
# put the originals back, byte for byte
cp -p $B/backup/DELIVERY_G8.json $RL/DELIVERY_G8.json
rm -rf $RL/g8_logs && cp -rp $B/backup/g8_logs $RL/g8_logs
( cd $RL && sha256sum -c $B/before.sha256 ) > $B/after.check 2>&1
restore=$?
echo "restore check: $(grep -c ': OK$' $B/after.check) of $(wc -l < $B/before.sha256) files identical, exit=$restore"
grep -E '"tests_run"|passed|FAILED|Error|Ran [0-9]+ tests' $B/test_g8.out | tail -6
$SC2PY - "$B" "$code" "$restore" <<'PY'
import json, re, sys
from pathlib import Path
b, code, restore = Path(sys.argv[1]), int(sys.argv[2]), int(sys.argv[3])
text = (b / 'test_g8.out').read_text()
rows = [json.loads(l) for l in text.splitlines() if l.startswith('{') and '"tests_run"' in l]
retest = b / 'retest/DELIVERY_G8.retest.json'
result = dict(suite_exit=code, restore_identical=restore == 0, summary=rows[-1] if rows else None,
              passed=(rows[-1].get('passed') if rows else False), ran=(re.findall(r'Ran (\d+) tests', (b / 'retest/g8_logs/test_g8.log').read_text())[-1:] if (b / 'retest/g8_logs/test_g8.log').is_file() else None),
              receipt_regenerated=retest.is_file(),
              retest_tests=json.loads(retest.read_text()).get('tests') if retest.is_file() else None)
(b / 'result.json').write_text(json.dumps(result, indent=1) + '\n')
print(json.dumps(result))
sys.exit(0 if code == 0 and restore == 0 and result['passed'] else 1)
PY
