#!/bin/bash
set -euo pipefail
source paper_coev/coev_v11/env.sh
exec >> "$O/launch.log" 2>&1
date -Is
while [ ! -f "$O/smoke0.exit" ];do sleep 5;done
bash paper_coev/coev_v11/freeze.sh
exec bash paper_coev/coev_v11/main.sh
