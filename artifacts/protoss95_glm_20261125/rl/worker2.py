"""Rollout worker, second version. Runs inside the SMAC virtualenv (numpy only).

RL_ARM=<memless|hist|histshuf> rl/worker2.py <worker id> <episodes per shard> <prior>
Plays fresh random natural openings with the baseline deployment plus the residual policy (sampling) and writes
shards to rl/runs/<arm>/rollouts/. The opening of worker w's j-th episode is a fixed function of (w, j), so every
arm trains on the same sequence of openings. Weights are reloaded whenever rl/runs/<arm>/weights/current.npz changes.
"""
import os
import random
import shutil
import sys
import time
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
STUDY = HERE.parent
ROOT = STUDY.parents[1]
sys.dont_write_bytecode = True
sys.path.insert(0, str(STUDY / 'trials'))
sys.path.insert(0, str(STUDY / 'skills'))
sys.path.insert(0, str(HERE))
import run  # noqa: E402
import rlfeat2  # noqa: E402
import rlnet2  # noqa: E402
import support11  # noqa: E402
from confirmation import reuse  # noqa: E402
from bridge.scenarios import generate_manifest, validate_manifest  # noqa: E402

n = run.n
OLD = ROOT / 'artifacts/dual_track_20261122/protoss'
SEED_LO, SEED_HI = 310000000, 319999999
ARM = os.environ.get('RL_ARM', 'memless')
FEAT = os.environ.get('RL_FEAT', ARM)
DIM = rlfeat2.DIMS[FEAT]
RUN = HERE / 'runs' / ARM


def opening_seed(worker, episode):
    return SEED_LO + (worker * 1000003 + episode * 7919) % (SEED_HI - SEED_LO)


class Team:
    """Baseline deployment for the five orders, then the residual policy on top (one instance per game)."""

    telemetry = {}

    def __init__(self, worker, weights, prior, seed):
        self.host = worker
        self.w = weights
        self.prior = prior
        self.rng = np.random.default_rng(seed)
        self.inner = support11.TeamPolicy('hold=on|p_f_len=64')
        self.tracker = rlfeat2.Tracker()
        self.x, self.alive, self.mask, self.base, self.acts, self.logp, self.val = [], [], [], [], [], [], []

    def act(self, payload, base_actions):
        state = payload['state']
        orders = list(self.inner.act(payload, base_actions))
        obs = rlfeat2.from_payload(state, orders)
        obs['legalarray'] = np.stack([obs['legal']['u%d' % i] for i in range(5)])
        x, alive, compact = rlfeat2.features(obs, orders, self.tracker, FEAT)
        logits, h2 = rlnet2.forward(self.w, x)
        logits = logits.copy()
        logits[~obs['legalarray']] = -1e9
        rows = np.arange(5)
        logits[rows, np.array(orders)] += self.prior
        shifted = logits - logits.max(1, keepdims=True)
        prob = np.exp(shifted)
        prob /= prob.sum(1, keepdims=True)
        action = np.array([self.rng.choice(rlfeat2.N_ACT, p=prob[i]) if alive[i] else 0 for i in rows], np.int64)
        logp = np.array([np.log(max(1e-9, prob[i, action[i]])) if alive[i] else 0. for i in rows], np.float32)
        self.x.append(x)
        self.alive.append(alive)
        self.mask.append(obs['legalarray'])
        self.base.append(np.array(orders, np.int64))
        self.acts.append(action)
        self.logp.append(logp)
        self.val.append(rlnet2.value_of(self.w, h2, alive))
        self.tracker.update(obs, compact)
        return [int(a) for a in action]


def play(scenario, env_args, folder, team):
    sys.path.insert(0, str(ROOT / 'artifacts/route_return_v2_20261119/evaluation'))
    from evaluate import previous_helpers
    previous_helpers()
    sys.path.insert(0, str(n.BASE / 'runtime'))
    from team_match import TeamMatch
    from timing_runtime import CONTRACT, TimingMatch, make_policy
    match = TeamMatch(scenario, env_args, folder, n.read(CONTRACT), make_policy('K1'), plan='injured', rng_seed=scenario['sc2_seed'])
    match.team = team
    try:
        while not match.done:
            match.step()
        return match.finish(folder / 'episode.SC2Replay')
    finally:
        match.close()


def load_weights(path, stamp):
    if not path.exists():
        return None, stamp
    if path.stat().st_mtime != stamp:
        with np.load(path) as data:
            return {k: np.array(data[k]) for k in data.files}, path.stat().st_mtime
    return None, stamp


def main(worker_id, per_shard, prior):
    out = RUN / 'rollouts'
    out.mkdir(parents=True, exist_ok=True)
    while not (RUN / 'weights' / 'current.npz').exists():
        time.sleep(2)
    weights, stamp = load_weights(RUN / 'weights' / 'current.npz', None)
    config = n.read(OLD / 'manifests' / 'learn.json')['env_args']
    tmp = STUDY / 'trials' / 'tmp' / ('rl2_%s_%d' % (ARM, worker_id))
    tmp.mkdir(parents=True, exist_ok=True)
    shard, episode = [], 0
    with reuse():
        while True:
            fresh, stamp = load_weights(RUN / 'weights' / 'current.npz', stamp)
            if fresh is not None:
                weights = fresh
            seed = opening_seed(worker_id, episode)
            episode += 1
            manifest = generate_manifest(config, 1, seed)
            validate_manifest(manifest)
            folder = tmp / str(seed)
            folder.mkdir(exist_ok=True)
            team = Team(worker_id, weights, prior, seed)
            try:
                ep = play(manifest['episodes'][0], manifest['env_args'], folder, team)
            except BaseException:
                import traceback
                with (folder / 'error.log').open('a') as f:
                    traceback.print_exc(file=f)
                shutil.rmtree(folder, ignore_errors=True)
                time.sleep(2)
                continue
            shutil.rmtree(folder, ignore_errors=True)
            T = len(team.x)
            if not (np.isfinite(np.asarray(team.x)).all() and np.isfinite(np.asarray(team.val)).all()):
                continue
            shard.append(dict(x=np.asarray(team.x, np.float32), alive=np.asarray(team.alive, bool), mask=np.asarray(team.mask, bool),
                              base=np.asarray(team.base, np.int64), act=np.asarray(team.acts, np.int64), logp=np.asarray(team.logp, np.float32),
                              val=np.asarray(team.val, np.float32), length=T, outcome=1. if ep['outcome'] == 'win' else 0., seed=seed))
            if len(shard) == per_shard:
                T = max(s['length'] for s in shard)
                stack = lambda key: np.stack([np.pad(s[key], ((0, T - s['length']),) + ((0, 0),) * (s[key].ndim - 1)) for s in shard])
                data = dict(x=stack('x'), alive=stack('alive'), mask=stack('mask'), base=stack('base'), act=stack('act'), logp=stack('logp'), val=stack('val'),
                            length=np.array([s['length'] for s in shard]), outcome=np.array([s['outcome'] for s in shard]), seed=np.array([s['seed'] for s in shard]))
                target = out / ('w%02d_%d.npz' % (worker_id, episode // per_shard))
                with open(target.with_suffix('.tmp'), 'wb') as f:
                    np.savez(f, **data)
                os.replace(target.with_suffix('.tmp'), target)
                shard = []


if __name__ == '__main__':
    random.seed(int(sys.argv[1]))
    main(int(sys.argv[1]), int(sys.argv[2]), float(sys.argv[3]))
