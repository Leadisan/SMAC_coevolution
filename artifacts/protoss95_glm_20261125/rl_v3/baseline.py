"""Read-only G adapter. All study globals are reset at episode boundaries.

One native match per process at a time. Instances may be interleaved for a
same-observation shadow check: their Python/C settings are saved independently.
No frozen module, manifest, shared library or checkpoint is rewritten.
"""
from contextlib import contextmanager
from copy import deepcopy
import ctypes
import hashlib
import importlib
import importlib.util
import json
from pathlib import Path
import sys
import threading

HERE = Path(__file__).resolve().parent
STUDY = HERE.parent
ROOT = STUDY.parents[1]
ARM_PATH = STUDY / 'trials/arms/k_kiteafter.json'
G_ARM_SHA256 = 'd2189e7b11073778a4b8896a96e428905a8ca0aed59749ce247af3667e6d7a8a'
G_VARIANT = 'hold=on|p_f_len=64|enroute=always|hold_muster=on|contact=1|combat=kite'
C_DEFAULTS = dict(glm_threshold=-1., glm_length=0., glm_w_hp=.78,
                  glm_w_shots=.35, glm_w_change=1.75)
_LOCK = threading.RLock()
_SUPPORT = None
_SPEC = importlib.util.spec_from_file_location


def sha256(path):
    h = hashlib.sha256()
    with Path(path).open('rb') as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b''):
            h.update(block)
    return h.hexdigest()


def verify_g():
    if sha256(ARM_PATH) != G_ARM_SHA256:
        raise ValueError('Frozen G manifest was replaced')
    arm = json.loads(ARM_PATH.read_text())
    if arm['variant'] != G_VARIANT or arm['module'] != str((STUDY / 'skills/support14.py').relative_to(ROOT)):
        raise ValueError('Unexpected G manifest')
    for name, digest in arm['sources'].items():
        if sha256(ROOT / name) != digest:
            raise ValueError('Frozen G source mismatch: ' + name)
    return dict(arm_sha256=sha256(ARM_PATH), source_count=len(arm['sources']), variant=G_VARIANT)


def _redirect(name, path, *args, **kwargs):
    original = ROOT / 'artifacts/team_tactics_20261119/split_muster.py'
    if path is not None and Path(path).resolve() == original:
        path = STUDY / 'team_tactics/split_muster_v5.py'
    return _SPEC(name, path, *args, **kwargs)


@contextmanager
def _loader_scope():
    previous = importlib.util.spec_from_file_location
    importlib.util.spec_from_file_location = _redirect
    try:
        yield
    finally:
        importlib.util.spec_from_file_location = previous


def _modules():
    global _SUPPORT
    sys.dont_write_bytecode = True
    for p in (ROOT / 'SMAC_skills/skills', STUDY / 'skills'):
        if str(p) not in sys.path:
            sys.path.insert(0, str(p))
    if _SUPPORT is None:
        previous = importlib.util.spec_from_file_location
        try:
            _SUPPORT = importlib.import_module('support14')
        finally:
            # muster8 installs a process-wide import hook; keep it scoped here.
            importlib.util.spec_from_file_location = previous
    return _SUPPORT, importlib.import_module('opening_config'), ctypes.CDLL(str(STUDY / 'skills/fm/combat_glm2.so'))


def _capture(config, lib):
    return dict(config=deepcopy(config.CONFIG), state=deepcopy(config.STATE),
                c={k: ctypes.c_double.in_dll(lib, k).value for k in C_DEFAULTS})


def _restore(config, lib, snapshot):
    config.CONFIG.clear()
    config.CONFIG.update(deepcopy(snapshot['config']))
    config.STATE.clear()
    config.STATE.update(deepcopy(snapshot['state']))
    for key, value in snapshot['c'].items():
        ctypes.c_double.in_dll(lib, key).value = value


class FrozenG:
    """Fresh controller plus explicitly isolated mutable globals per episode."""
    def __init__(self):
        self.telemetry = {}
        self.reset()

    def reset(self):
        with _LOCK:
            module, config, lib = _modules()
            _restore(config, lib, dict(config={'dispersed': 'muster_contact'}, state={}, c=C_DEFAULTS))
            with _loader_scope():
                self.policy = module.TeamPolicy(G_VARIANT)
            self.snapshot = _capture(config, lib)
            self.telemetry = {}

    def act(self, payload, base_actions):
        with _LOCK:
            _, config, lib = _modules()
            _restore(config, lib, self.snapshot)
            with _loader_scope():
                commands = self.policy.act(payload, list(base_actions))
            self.snapshot = _capture(config, lib)
            self.telemetry = deepcopy(self.policy.telemetry)
            return list(map(int, commands))


def poison_globals_for_test():
    """A deliberately incompatible previous episode for the reset regression."""
    with _LOCK:
        _, config, lib = _modules()
        _restore(config, lib, dict(config={'dispersed': 'focus', 'p': {'f_len': 1}},
                                 state={'phase': 'poisoned', 'age': 999},
                                 c={k: 999. for k in C_DEFAULTS}))


def assert_clean_g(controller):
    snap = controller.snapshot
    assert snap['state'] == {}, snap
    assert snap['config']['combat'] == 'kite', snap
    expected = dict(C_DEFAULTS, glm_length=64.)
    assert snap['c'] == expected, snap
    return True
