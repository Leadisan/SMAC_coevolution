"""Random-access public PPO traces.

One zlib record per episode, including the T+1-th observation, even at a budget
cut. The episode index is in the job receipt. Each record contains compressed
JSON followed by compressed little-endian float32 public observations. There
is deliberately no argument accepting the critic state or the reset spec.
"""
from hashlib import sha256
import json
from pathlib import Path
import zlib

import numpy as np

from .common import require


class TrainingArchive:
    def __init__(self, path, workers):
        self.path = Path(path)
        self.out = self.path.open('xb')
        self.hash = sha256()
        self.index = []
        self.obs = [[] for _ in range(workers)]
        self.steps = [0] * workers
        self.resets = [0] * workers

    def transition(self, w, frame, obs, reward, shaping, credit):
        require(frame['step'] == len(self.obs[w]) and frame['commands'], 'training trace clock')
        self.obs[w].append(np.asarray(obs, dtype='<f4').tobytes())
        frame.update(term=False, reward=float(reward), shaping=float(shaping),
                     credit=credit.tolist())

    def finish(self, w, telemetry, obs, win):
        """win=None records a still-live game cut by the PPO training budget."""
        frames = telemetry['trace']
        count = len(self.obs[w])
        require(count > 0 and count+1 == len(frames) and not frames[-1]['commands'],
                'missing public successor')
        frames[-1]['term'] = win is not None
        self.obs[w].append(np.asarray(obs, dtype='<f4').tobytes())
        require(all(len(x) == len(self.obs[w][0]) for x in self.obs[w]), 'observation shape changed')
        packed = zlib.compress(json.dumps(frames, separators=(',', ':'), allow_nan=False).encode(), 1)
        raw = zlib.compress(b''.join(self.obs[w]), 1)
        block = packed + raw
        summary = {k:telemetry[k] for k in
                   ('opening_cell','roster','entries','parallel_steps','contact','first_loss')}
        transfer=any(prev!='base' and prev!=cur and hp>0
                     for a,b in zip(frames,frames[1:-1])
                     for prev,cur,hp in zip(a['roles'],b['roles'],b['hp'],strict=True))
        self.index.append(dict(transfer=transfer,i=len(self.index), env=w, reset=self.resets[w], steps=count, win=win,
                               start=self.steps[w]*len(self.obs)+w, offset=self.out.tell(),
                               size=len(block), json_bytes=len(packed), sha=sha256(block).hexdigest(),
                               **summary))
        require(self.out.write(block) == len(block), 'short training trace write')
        self.hash.update(block)
        self.steps[w] += count
        self.resets[w] += 1
        self.obs[w].clear()

    def seal(self, stats):
        require(not any(self.obs), 'unflushed training trace')
        self.out.close()
        workers = len(self.steps)
        require(all(n*workers == stats['steps'] for n in self.steps), 'missing training transitions')
        stats['archived_steps'] = sum(self.steps)
        stats['archived_episodes'] = len(self.index)
        stats['archived_truncated'] = sum(e['win'] is None for e in self.index)
        archive = dict(path=str(self.path), sha=self.hash.hexdigest(), workers=workers, episodes=self.index)
        validate_archive(dict(archive=archive,stats=stats))
        return archive

    def close(self):
        self.out.close()


def validate_archive(receipt, deep=False):
    """Account for every lane's transitions and check the on-disk size and optional digest."""
    idx, stats = receipt['archive'], receipt['stats']
    workers = idx['workers']
    starts = list(range(workers))
    resets = [0]*workers
    cut = [False]*workers
    wins = done = size = 0
    for i, e in enumerate(idx['episodes']):
        w = e['env']
        require(0 <= w < workers and e['i'] == i and e['start'] == starts[w]
                and e['reset'] == resets[w] and not cut[w] and e['steps'] > 0
                and e['offset'] == size and 0 < e['json_bytes'] < e['size'], 'archive discontinuity')
        starts[w] += workers*e['steps']
        resets[w] += 1
        size += e['size']
        cut[w] = e['win'] is None
        wins += int(e['win'] is True)
        done += int(not cut[w])
    path = Path(idx['path'])
    require(size == path.stat().st_size and wins == stats['wins'] and done == stats['episodes']
            and len(idx['episodes']) == stats['archived_episodes']
            and sum(cut) == stats['archived_truncated'] and stats['archived_steps'] == stats['steps']
            and all(t == stats['steps']+w for w,t in enumerate(starts)), 'archive coverage mismatch')
    if deep:
        h = sha256()
        with path.open('rb') as src:
            for block in iter(lambda:src.read(1<<20), b''):
                h.update(block)
        require(h.hexdigest() == idx['sha'], 'training archive hash')
    return True


def read_episode(receipt, i, *, include_obs=False):
    """Return one trajectory by zero-based receipt index. No path supplied by the caller."""
    idx = receipt['archive']
    require(type(i) is int and 0 <= i < len(idx['episodes']), 'training episode index')
    e = idx['episodes'][i]
    with Path(idx['path']).open('rb') as src:
        src.seek(e['offset'])
        block = src.read(e['size'])
    require(i == e['i'] and sha256(block).hexdigest() == e['sha'], 'training episode hash')
    split = e['json_bytes']
    frames = json.loads(zlib.decompress(block[:split]))
    require(len(frames) == e['steps']+1 and frames[-1]['term'] == (e['win'] is not None),
            'training episode boundary')
    if include_obs:
        raw = np.frombuffer(zlib.decompress(block[split:]), dtype='<f4').reshape(len(frames),5,-1)
        for f, o in zip(frames, raw, strict=True):
            f['public_obs'] = o.tolist()
    return frames
