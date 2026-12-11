"""Isolate all new writes; reuse old modules without their cache side effects."""
import os
from pathlib import Path
import sys
import tempfile

HERE = Path(__file__).resolve().parent
STUDY = HERE.parent
ROOT = STUDY.parent.parent
TEMP_ROOT = ROOT / '.tmp_rlv4'


def output_path(path):
    resolved = Path(path).expanduser().resolve()
    if not resolved.is_relative_to(HERE):
        raise ValueError('G-7 outputs must remain inside rl_v4: ' + str(resolved))
    return resolved


def configure_runtime():
    sys.dont_write_bytecode = True
    os.environ['PYTHONDONTWRITEBYTECODE'] = '1'
    TEMP_ROOT.mkdir(parents=True, exist_ok=True)
    for key in ('TMPDIR', 'TEMP', 'TMP'):
        os.environ[key] = str(TEMP_ROOT)
    tempfile.tempdir = str(TEMP_ROOT)
    for key, name in (('XDG_CACHE_HOME', 'cache'), ('TORCHINDUCTOR_CACHE_DIR', 'inductor'),
                      ('TRITON_CACHE_DIR', 'triton'), ('MPLCONFIGDIR', 'matplotlib')):
        directory = HERE / 'runs' / name
        directory.mkdir(parents=True, exist_ok=True)
        os.environ[key] = str(directory)
    for directory in (STUDY, ROOT / 'artifacts/tz90_20261129', ROOT):
        if str(directory) not in sys.path:
            sys.path.insert(0, str(directory))
    # These are process-local function redirects, not edits to imported sources.
    # Old data/rollout modules invoke configure_runtime at import time. Redirect
    # before importing them so concurrent rl_v3/zerg_rl jobs are unaffected.
    import rl_v3.paths as legacy_paths
    legacy_paths.configure_runtime = configure_runtime
    legacy_paths.output_path = output_path
    return TEMP_ROOT
