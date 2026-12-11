#!/bin/bash
# Work order #L-8, Round 1: everything that follows the driver, run by itself once the driver has exited.
#   l8_round1_finish.sh <pid of the driver> <L8_T0 of this window>
#  1. wait for the driver (30 s heartbeats into logs/l8_round1_finish.out);
#  2. if it exited without its "B end" line, one resumable restart attempt (the driver itself still obeys the
#     watchdog's STOP / ARM_STOP markers and the time guard, so a stopped run is not revived);
#  3. the evaluation tables and pure-behaviour diagnostics of every group with complete evaluations;
#  4. the game ledger and the wrap-up check;
#  5. the diagnostics go into the report under Table 4; FINISHED tells the watchdog it may exit.
set -u
L8=/home/ubuntu/yunpan/RSI-STAR/artifacts/tz90_20261129/scripts
source $L8/l8_env.sh
PID=$1
export L8_T0=$2
STAGES="r1_base_s101+r1_rnd_s101;r1_latent4_s101"
OUT=$TZ90/logs/l8_round1_finish.out
note() { echo "$(date '+%F %T') $*" >> $OUT; }
note "finish chain waiting for driver $PID"
while kill -0 "$PID" 2>/dev/null; do sleep 30; done
note "driver $PID has exited: $(grep -c 'B end' $TZ90/logs/l8_r1_chain.out) 'B end' line(s)"
if ! grep -q '^.*B end:' $TZ90/logs/l8_r1_chain.out; then
  note "the driver left no 'B end' line: one resumable restart attempt"
  echo "=== resumable restart $(date +%T) after the driver $PID exited without its end line" >> $TZ90/logs/l8_r1_chain.out
  $SC2PY $L8/l8_r1.py --stages "$STAGES" --kl 0 --group-baseline 0.5 --terminal-hp-coef 0 --gpu 1 >> $TZ90/logs/l8_r1_chain.out 2>&1
  note "restart attempt exited with $?"
fi
note "diagnostics start"
OMP_NUM_THREADS=6 OPENBLAS_NUM_THREADS=6 $TRAINPY $L8/l8_r1_diagnostics.py --out $TZ90/logs/l8_r1_diagnostics.md > $TZ90/logs/l8_r1_diagnostics.out 2>&1
note "diagnostics exited with $? ($(wc -c < $TZ90/logs/l8_r1_diagnostics.md 2>/dev/null) bytes)"
$SC2PY $L8/l8_ledger.py > /dev/null 2>&1
note "ledger exited with $?"
$SC2PY $L8/l8_final_check.py > /dev/null 2>&1
note "wrap-up check exited with $?"
$SC2PY - <<EOF
from pathlib import Path
report = Path('$TZ90/l8_round0_round1_report.md')
diagnostics = Path('$TZ90/logs/l8_r1_diagnostics.md')
text = report.read_text()
old = '**进展（12-07 12:59 更新）**：用户确认后，种子 101 的三组已于 12-07 12:59:52 启动（\`base101+rnd101\` 交替，随后 \`latent101\`），以该时刻为新的时间守卫起点。种子 202 的三组按用户选择不跑。结果见本节末尾（跑完后补入）。下面保留启动前的说明。\n'
new = '**进展（%s 更新）**：用户确认后，种子 101 的三组已于 12-07 12:59:52 启动（\`base101+rnd101\` 交替，随后 \`latent101\`），以该时刻为新的时间守卫起点。种子 202 的三组按用户选择不跑。驱动已结束，下面的 4.1 节是脚本自动生成的结果表（行为描述符、分歧矩阵、坍缩判定与路由在 l8_r1_diagnostics.py 能算出的范围内）。下面 4.2 节保留启动前的说明。\n' % __import__('time').strftime('%m-%d %H:%M')
if old in text:
    text = text.replace(old, new)
    body = diagnostics.read_text() if diagnostics.is_file() else '（诊断脚本没有产出，见 logs/l8_r1_diagnostics.out）'
    marker = '### 4.0 首轮执行中断的说明\n'
    assert marker in text
    text = text.replace(marker, '### 4.1 结果（脚本自动生成）\n\n' + body.rstrip() + '\n\n### 4.2 首轮执行中断的说明与启动前的准备\n')
    report.write_text(text)
else:
    print('report: the progress paragraph was not found; Table 4 not filled')
EOF
note "report step exited with $?"
touch $L8_STATE/FINISHED
note "FINISHED written; the watchdog exits once no process of this run is left"
