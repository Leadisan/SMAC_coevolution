"""Zerg schema-3 adapters. Importing never starts training or SC2."""
from pathlib import Path
import sys

ROOT = Path('/home/ubuntu/yunpan/RSI-STAR')
STUDY = ROOT / 'artifacts/protoss95_glm_20261125'
if str(STUDY) not in sys.path:
    sys.path.insert(0, str(STUDY))
from rl_v3.paths import configure_runtime
configure_runtime()
