"""Run rl_v3/bc_train.py's main() unchanged, with a shorter temp directory for the training interpreter.

rl_v3 keeps its temporary files in rl_v3/runs/tmp. Four DataLoader workers need multiprocessing sockets whose path is
the temp directory plus 32 characters: 109 characters there, beyond the 107 a Unix socket allows, so the requested
--workers 4 cannot start under that default ("AF_UNIX path too long"). This launcher imports the untouched training
module (its own runtime configuration still keeps outputs and caches under rl_v3/runs), points tempfile's tempdir at
<study>/tmp, which is still inside the study and leaves socket paths at 98 characters, and calls main() with the very
same command-line arguments. Nothing under rl_v3/ is modified.

    /home/ubuntu/yunpan/RSI-STAR/.venv-coevolution/bin/python trials/bc_train_launch.py <the bc_train.py arguments>
"""
import os
import sys
import tempfile
from pathlib import Path

STUDY = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(STUDY / 'rl_v3'))
sys.argv = ['rl_v3/bc_train.py'] + sys.argv[1:]
import bc_train  # noqa: E402  runs rl_v3.paths.configure_runtime() on import

short = STUDY / 'tmp'
short.mkdir(exist_ok=True)
tempfile.tempdir = str(short)
for name in ('TMPDIR', 'TMP', 'TEMP'):
    os.environ[name] = str(short)
if __name__ == '__main__':
    bc_train.main()
