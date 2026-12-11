"""Complete two small developmental ablations sequentially with one local game process."""
import sys
sys.dont_write_bytecode=True
from pathlib import Path
import runpy
base=Path(__file__).resolve().parent
for name in ['dev_actor_probes.py','check_assignments.py']:
    runpy.run_path(str(base/name),run_name='__main__')
