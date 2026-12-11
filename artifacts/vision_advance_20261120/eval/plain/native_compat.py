"""Keep the local evaluation module separate from the historic native 'evaluate' import."""
from pathlib import Path
import sys

import diagnose

# diagnose imported this study's evaluate.py under the short name. The historic
# native engine later requests a different evaluate.py from its own sys.path.
sys.modules.pop("evaluate", None)
diagnose.run.__file__ = str(Path(__file__).resolve())

if __name__ == "__main__":
    op, *args = sys.argv[1:]
    if op == "one":
        split, arm, index, folder = args
        diagnose.guard(split, arm)
        diagnose.run.native.one(split, arm, int(index), Path(folder))
    elif op == "batch":
        diagnose.run.batch(diagnose.S, diagnose.A, args[0])
