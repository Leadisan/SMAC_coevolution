"""Torch-free sealed-panel admission for collection and training indexes.

The original rl_v3.data guard cannot be imported by the native SC2 interpreter:
that module eagerly imports torch. These small JSON-only checks preserve its
path/seed/scenario rules and the Zerg guard, and additionally seal the declared
sh2 panel. No panel contents or source files are modified.
"""
from functools import lru_cache
import json
from pathlib import Path
import re

from .paths import ROOT, STUDY

FORMAL_PANEL = re.compile(r'^(?:(?:test|big)\d+|sh2|final.*|formal.*|[tz]_formal.*)$', re.I)
ZERG_FORMAL_PANEL = re.compile(r'(?:[tz]_)?(?:formal|final|test).*', re.I)


def _sealed_paths():
    paths = set((ROOT/'artifacts/tz90_20261129/manifests').glob('*formal*.json'))
    paths.update(path for path in (STUDY/'trials/manifests').glob('*.json')
                 if FORMAL_PANEL.fullmatch(path.stem))
    return tuple(sorted(paths))


@lru_cache(maxsize=1)
def _formal_openings():
    """Snapshot immutable formal identities once per worker process."""
    seeds, scenarios = set(), set()
    for path in _sealed_paths():
        for ep in json.loads(path.read_text())['episodes']:
            seeds.add(str(ep['sc2_seed']))
            scenarios.add(str(ep['sha256']))
    return frozenset(seeds), frozenset(scenarios)


def assert_development_source(path, panel, seed=None, scenario=None):
    path = Path(path)
    if any(FORMAL_PANEL.fullmatch(part) for part in (*path.parts, *path.resolve().parts, str(panel))):
        raise ValueError(f'formal panel in training data: {path}')
    seeds, scenarios = _formal_openings()
    if (seed is not None and str(seed) in seeds) or (scenario and str(scenario) in scenarios):
        raise ValueError(f'formal opening in training data: {path} {seed}')


def assert_training_opening(path, seed, scenario):
    """Preserve the stricter Zerg filename guard and shared identity exclusion."""
    path = Path(path).resolve()
    if any(ZERG_FORMAL_PANEL.fullmatch(part) for part in path.parts):
        raise ValueError('formal panel cannot enter training')
    assert_development_source(path, path.stem, seed, scenario)
