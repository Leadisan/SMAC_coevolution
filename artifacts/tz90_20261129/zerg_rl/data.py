"""Torch-free manifest admission; training indexes reuse whole-episode rl_v3 data."""
import json
import re
from pathlib import Path
from . import ROOT


def assert_training_opening(path, seed, scenario):
    path = Path(path).resolve()
    if any(re.fullmatch(r'(?:[tz]_)?(?:formal|final|test).*', x, re.I) for x in path.parts):
        raise ValueError('formal panel cannot enter training')
    folder = ROOT/'artifacts/tz90_20261129/manifests'
    for file in folder.glob('*formal*.json'):
        for ep in json.loads(file.read_text())['episodes']:
            if ep['sc2_seed'] == seed or ep['sha256'] == scenario:
                raise ValueError('formal opening cannot enter training')


def shard_files(paths):
    from rl_v3.data import shard_files as index
    return index(paths, race='zerg')
