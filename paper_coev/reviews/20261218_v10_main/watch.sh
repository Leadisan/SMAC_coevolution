#!/bin/bash
set -euo pipefail
source paper_coev/coev_v10/env.sh
Z=paper_coev/reviews/20261218_v10_main
exec "$P" -Bu "$Z/watch_transport.py" >>"$Z/watch.log" 2>&1
