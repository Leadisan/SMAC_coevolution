#!/bin/bash
# One compact status block of the Round 1 run (work order #L-8).
#   l8_poll.sh [seconds to wait first]
source /home/ubuntu/yunpan/RSI-STAR/artifacts/tz90_20261129/scripts/l8_env.sh
[ -f $TZ90/scripts/l8_state/T0_round1 ] && export L8_T0=$(cat $TZ90/scripts/l8_state/T0_round1)
[ -n "$1" ] && sleep "$1"
R=$S/rl_v4/runs/r1_explore
printf '%s +%s | ' "$(date +%T)" "$(l8_hhmm)"
for g in r1_base_s101 r1_rnd_s101 r1_latent4_s101; do
  [ -d $R/$g ] || continue
  gens=$(ls $R/$g/g*/model.pt 2>/dev/null | wc -l)
  cur=$(ls -d $R/$g/g*/sample 2>/dev/null | tail -1)
  files=$(find $cur -name result.json -path '*_*/*' 2>/dev/null)
  eps=$(echo "$files" | grep -c .)
  wins=$(echo "$files" | xargs -r grep -ho '"outcome": "[a-z]*"' | grep -c '"win"')
  ev=$(ls $R/$g/eval_*/summary.json $R/$g/eval_*/z*/summary.json 2>/dev/null | wc -l)
  gen=$(basename $(dirname "$cur") 2>/dev/null | tr -dc '0-9'); gen=$((10#${gen:-0}))
  printf '%s: %d gens trained, g%02d sampling %s/400 (%s wins), evals %s | ' "${g#r1_}" "$gens" "$gen" "$eps" "$wins" "$ev"
done
printf 'SC2 %s | %s | data %s GB, root %s MB | SC2-start retries %s, problems %s\n' "$(l8_sc2)" "$(tail -1 $TZ90/scripts/l8_state/watchdog.status | grep -o 'running\|STOPPED.*' | cut -c1-40)" "$(l8_free_data)" "$(l8_free_root)" "$(grep -c relaunched $TZ90/logs/l8_r1_chain.out)" "$(grep -cE 'ARM |PROBLEM|EVAL (FAILED|SKIPPED)|Traceback' $TZ90/logs/l8_r1_chain.out)"
grep -E "ARM |PROBLEM|EVAL (FAILED|SKIPPED)|Traceback|GROUP |stage |eval done" $TZ90/logs/l8_r1_chain.out | tail -3 | cut -c25-190
