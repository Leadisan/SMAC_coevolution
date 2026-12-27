#!/usr/bin/env bash
set -euo pipefail
if [[ $# != 3 ]]; then
  echo "Usage: $0 check|train|eval LANE NUM_LANES" >&2
  exit 2
fi
cd "$(dirname "$0")/../../.."
source paper_coev/p9/env.sh craft
if [[ "$1" == check ]]; then
  export JAX_PLATFORMS=cpu CUDA_VISIBLE_DEVICES=""
fi
exec "$P" -Bu paper_coev/p9_exchange/craft/exchange.py "$@"
