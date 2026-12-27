#!/usr/bin/env bash
set -euo pipefail
cd /home/ubuntu/yunpan/RSI-STAR
O=paper_coev/runs/bicoskill_v15_gpt
for s in 8100 8200 8300; do
  until [[ -f "$O/seed_$s/k0/reviewed.json" ]];do sleep 8;done
done
echo "running $$" > "$O/logs/probe.exit"
exec bash paper_coev/coev_v15_gpt/probe.sh
