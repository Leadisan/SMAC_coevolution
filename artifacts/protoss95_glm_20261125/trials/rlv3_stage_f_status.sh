#!/bin/bash
# One-screen status of the Stage F run: driver, processes, disk, generations done, breakers or notes.
cd "$(dirname "$0")/.."
pid=$(cat trials/rlv3_stage_f.pid 2>/dev/null)
printf '%s | driver %s | SC2 %s | free %s | GPU0 %s\n' "$(date +%H:%M:%S)" "$(kill -0 "$pid" 2>/dev/null && echo alive || echo DEAD)" \
  "$(ls -l /proc/[0-9]*/exe 2>/dev/null | grep -c 'SC2_x64')" "$(df -BG /home/ubuntu/yunpan | awk 'NR==2{print $4}')" \
  "$(nvidia-smi --query-gpu=memory.used,utilization.gpu --format=csv,noheader -i 0)"
[ -s trials/rlv3_ppo_curve_s3_f.jsonl ] && /home/ubuntu/yunpan/RSI-STAR/SMAC_skills/sc2_skill_adapter/.venv/bin/python - <<'PY'
import json
rows = [json.loads(l) for l in open('trials/rlv3_ppo_curve_s3_f.jsonl') if l.strip()]
for r in rows:
    t, d = r['train'], r['dev']
    print('  g%d: sampling %d/%d (%.1f%%) | vloss %.4f ent %.4f kl %.4f ref_kl %.4f | tracking %s | %.0fs' % (
        r['generation'], r['sampling']['wins'], r['episodes'], 100 * r['sampling']['win_rate'], t['value_loss'], t['entropy'],
        t['approx_kl'], t['reference_kl'], ('%d/300 (nat %d, hard %d)' % (d['overall']['wins'], d['natural']['wins'], d['hard']['wins'])) if d else '-', (r.get('elapsed_s') or 0)))
PY
grep -E 'CIRCUIT|STOPPED|note |finished after|left alone|own leftovers|another job' trials/rlv3_stage_f_progress.log | tail -4 | cut -c1-230
grep -E 'attempt [0-9]|left alone|training failed|sampling failed|Traceback' trials/rlv3_stage_f.out | tail -3 | cut -c1-200
grep -vE ' \$ |^[0-9: -]+\$ ' trials/rlv3_stage_f_progress.log | tail -2 | cut -c1-160
