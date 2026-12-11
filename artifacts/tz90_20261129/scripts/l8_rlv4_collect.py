"""Launcher that runs rl_v4.rollout in the SC2 interpreter, which has no torch (work order #L-8, phase B).

  l8_rlv4_collect.py <the arguments of rl_v4.rollout>

rl_v4.rollout with --purpose training imports rl_v4.data -> rl_v3.data -> rl_v3.model / rl_v3.legacy_model, and these
import torch at module level only to define their network classes. The interpreter that can drive SC2
(SMAC_skills/sc2_skill_adapter/.venv, Python 3.10) has no torch, and the interpreter that has torch
(.venv-coevolution, Python 3.11) cannot drive SC2; so the native training collection of G-7 cannot start as delivered
(G-7 ran CPU tests only, never a native training collection). This launcher registers a placeholder package named
torch whose only usable content is the empty base classes those module definitions need (torch.nn.Module,
torch.utils.data.Dataset). Every other attribute is an error, and instantiating or calling anything of the placeholder
is an error, so it can never take part in a computation. It then runs rl_v4.rollout.main() with the given arguments,
unchanged. The collection itself is NumPy-only in rl_v4.rollout (NumpyLatentPolicy), which is what the K=0 greedy
zero-difference check against zerg_rl confirms on real games. Nothing under rl_v3/, rl_v4/ or zerg_rl/ is modified
and no environment is changed.
"""
import signal
import sys
import types
from pathlib import Path

STUDY = Path('/home/ubuntu/yunpan/RSI-STAR/artifacts/protoss95_glm_20261125')
MESSAGE = 'torch is only a placeholder in the SC2 interpreter (it is not installed there): %s'


class Inert:
    """Base of every placeholder class: definable and subclassable, never instantiable or callable."""

    def __init__(self, *args, **kwargs):
        raise RuntimeError(MESSAGE % 'instantiation')

    def __call__(self, *args, **kwargs):
        raise RuntimeError(MESSAGE % 'call')


def placeholder_module(name, **attributes):
    module = types.ModuleType(name)
    module.__dict__.update(attributes, __path__=[], __version__='placeholder without torch')

    def missing(item, name=name):
        if item.startswith('__') and item.endswith('__'):
            raise AttributeError(item)
        raise ImportError(MESSAGE % (name + '.' + item))

    module.__getattr__ = missing
    sys.modules[name] = module
    return module


def placeholder():
    torch = placeholder_module('torch')
    torch.nn = placeholder_module('torch.nn', Module=type('Module', (Inert,), {}))
    torch.nn.functional = placeholder_module('torch.nn.functional')
    torch.utils = placeholder_module('torch.utils')
    torch.utils.data = placeholder_module('torch.utils.data', Dataset=type('Dataset', (Inert,), {}))


def main():
    for path in (STUDY, STUDY.parents[1]):
        if str(path) not in sys.path:
            sys.path.insert(0, str(path))
    placeholder()
    from rl_v4.rollout import main as collect
    collect()                                   # its return value is a report, not an exit status
    return 0


if __name__ == '__main__':
    def stop(signum, frame):
        raise KeyboardInterrupt('termination signal %d' % signum)
    signal.signal(signal.SIGTERM, stop)
    sys.exit(main())
