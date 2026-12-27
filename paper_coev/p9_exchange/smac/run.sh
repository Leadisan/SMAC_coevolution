#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/../../.."
phase=$1
lane=$2
lanes=$3
source paper_coev/p9/env.sh smac
export PYTHONPATH=$V/smac:$PYTHONPATH
sha256sum --check --quiet "$W/base.sha256" "$W/smac.sha256" "$W/planner.sha256"
if [[ "$phase" == check ]]; then export CUDA_VISIBLE_DEVICES=""; fi
exec "$Q" -Bu paper_coev/p9_exchange/smac/runner.py "$phase" "$lane" "$lanes"
