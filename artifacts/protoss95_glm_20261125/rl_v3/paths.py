"""Keep every runtime output, temporary file and library cache on the study disk."""
import os
from pathlib import Path
import sys
import tempfile

STUDY = Path(__file__).resolve().parent.parent
RUNS = STUDY / 'rl_v3/runs'
DATA_ROOT = Path('/home/ubuntu/yunpan')
TEMP_ROOT = DATA_ROOT / 'RSI-STAR/.tmp_rlv3'


def output_path(path):
    resolved = Path(path).expanduser().resolve()
    if not resolved.is_relative_to(DATA_ROOT / 'RSI-STAR'):
        raise ValueError('Output must remain inside RSI-STAR: ' + str(resolved))
    return resolved


def configure_runtime():
    temporary = TEMP_ROOT
    temporary.mkdir(parents=True, exist_ok=True)
    for name in ('TMPDIR', 'TMP', 'TEMP'):
        os.environ[name] = str(temporary)
    tempfile.tempdir = str(temporary)
    for name, folder in (('XDG_CACHE_HOME', 'cache'), ('TORCHINDUCTOR_CACHE_DIR', 'torchinductor'),
                         ('TRITON_CACHE_DIR', 'triton')):
        target = RUNS / folder
        target.mkdir(parents=True, exist_ok=True)
        os.environ[name] = str(target)
    os.environ['PYTHONDONTWRITEBYTECODE'] = '1'
    sys.dont_write_bytecode = True
    return temporary
