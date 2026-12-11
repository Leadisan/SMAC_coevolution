"""Rollout worker for the residual combat policy. Runs inside the SMAC virtualenv (numpy only).

rl/worker.py <worker id> <episodes per shard> <prior> : plays fresh random natural openings with the baseline
deployment plus the residual policy (sampling), and writes shards to rl/rollouts/. Weights are reloaded from
rl/weights/current.npz whenever the file changes. Training seeds come from a range reserved for this purpose.
"""
import json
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
import run  # noqa: E402  (sets up runner, native paths and the SC2 environment)
import rlfeat  # noqa: E402
import rlnet  # noqa: E402
import support11  # noqa: E402
from confirmation import reuse  # noqa: E402
from bridge.scenarios import generate_manifest, validate_manifest  # noqa: E402

n = run.n
OLD = ROOT / 'artifacts/dual_track_20261122/protoss'
SEED_LO, SEED_HI = 310000000, 319999999
TMAX = 210


class Rollout:
    def __init__(self, weights, prior, seed):
        self.w = {k: np.asarray(v, np.float32) for k, v in weights.items()}
        self.prior = prior
        self.rng = np.random.default_rng(seed)
        self.x, self.mask, self.base, self.act, self.logp, self.val, self.own, self.enemy = [], [], [], [], [], [], [], []

    def play(self, scenario, env_args, folder, inner_module):
        # the same import paths the frozen runner sets up before creating a game
        sys.path.insert(0, str(ROOT / 'artifacts/route_return_v2_20261119/evaluation'))
        from evaluate import previous_helpers
        previous_helpers()
        sys.path.insert(0, str(n.BASE / 'runtime'))
        from team_match import TeamMatch
        from timing_runtime import CONTRACT, TimingMatch, make_policy
        self.tracker = rlfeat.Tracker()
        self.inner = inner_module.TeamPolicy('hold=on|p_f_len=64')
        self.x, self.mask, self.base, self.act, self.logp, self.val, self.own, self.enemy = [], [], [], [], [], [], [], []
        worker = self

        class Team:
            telemetry = {}

            def act(self, payload, base_actions):
                state = payload['state']
                x, mask = rlfeat.features(state, worker.tracker)
                orders = list(worker.inner.act(payload, base_actions))
                alive = np.array([state['allies']['u%d' % i]['alive'] for i in range(5)])
                base = np.array([orders[i] if alive[i] else 0 for i in range(5)], np.int64)
                logits, _ = rlnet.forward(worker.w, x)
                logits = logits.copy()
                logits[~mask] = -1e9
                rows = np.arange(5)
                logits[rows, base] += worker.prior
                shifted = logits - logits.max(1, keepdims=True)
                prob = np.exp(shifted)
                prob /= prob.sum(1, keepdims=True)
                action = np.array([worker.rng.choice(rlfeat.N_ACT, p=prob[i]) if alive[i] else 0 for i in rows], np.int64)
                logp = np.array([np.log(max(1e-9, prob[i, action[i]])) if alive[i] else 0. for i in rows], np.float32)
                worker.x.append(x)
                worker.mask.append(mask)
                worker.base.append(base)
                worker.act.append(action)
                worker.logp.append(logp)
                worker.val.append(rlnet.value_of(worker.w, x, alive.astype(np.float32)))
                worker.own.append(sum(u['health'] + u['shield'] for u in state['allies'].values() if u['alive']) / worker.tracker.roster_max)
                worker.tracker.update(state)
                worker.enemy.append(worker.tracker.enemy_total())
                return [int(a) for a in action]

        match = TeamMatch(scenario, env_args, folder, n.read(CONTRACT), make_policy('K1'), plan='injured', rng_seed=scenario['sc2_seed'])
        match.team = Team()
        try:
            while not match.done:
                match.step()
            # one entry after the last step, so every reward is a difference of consecutive observations
            state = match.payload['state']
            worker.own.append(sum(u['health'] + u['shield'] for u in state['allies'].values() if u['alive']) / worker.tracker.roster_max)
            worker.tracker.update(state)
            worker.enemy.append(worker.tracker.enemy_total())
            ep = match.finish(folder / 'episode.SC2Replay')
            if ep['info'].get('battle_won'):
                worker.enemy[-1] = 0.
        finally:
            match.close()
        return ep


def load_weights(path, stamp):
    if path.stat().st_mtime != stamp:
        with np.load(path) as data:
            return {k: np.array(data[k]) for k in data.files}, path.stat().st_mtime
    return None, stamp


def main(worker_id, per_shard, prior):
    out = HERE / 'rollouts'
    out.mkdir(exist_ok=True)
    weights, stamp = load_weights(HERE / 'weights' / 'current.npz', None)
    rng = np.random.default_rng(1000 + worker_id)
    config = n.read(OLD / 'manifests' / 'learn.json')['env_args']
    tmp = STUDY / 'trials' / 'tmp' / ('rl_%d' % worker_id)
    tmp.mkdir(parents=True, exist_ok=True)
    shard, count = [], 0
    with reuse():
        while True:
            fresh, stamp = load_weights(HERE / 'weights' / 'current.npz', stamp)
            if fresh is not None:
                weights = fresh
            seed = int(rng.integers(SEED_LO, SEED_HI + 1))
            manifest = generate_manifest(config, 1, seed)
            validate_manifest(manifest)
            scenario = manifest['episodes'][0]
            folder = tmp / str(seed)
            folder.mkdir(exist_ok=True)
            rollout = Rollout(weights, prior, seed)
            try:
                ep = rollout.play(scenario, manifest['env_args'], folder, support11)
            except BaseException as exc:  # a failed episode is dropped, never counted as a loss
                with (folder / 'error.log').open('a') as f:
                    import traceback
                    traceback.print_exc(file=f)
                shutil.rmtree(folder, ignore_errors=True)
                time.sleep(2)
                continue
            shutil.rmtree(folder, ignore_errors=True)
            T = len(rollout.x)
            if not np.isfinite(np.asarray(rollout.x)).all() or not np.isfinite(np.asarray(rollout.own + rollout.enemy + rollout.val, np.float64)).all():
                continue  # a non-finite rollout is dropped, never trained on
            shard.append(dict(
                x=np.asarray(rollout.x, np.float32), mask=np.asarray(rollout.mask, bool), base=np.asarray(rollout.base, np.int64),
                act=np.asarray(rollout.act, np.int64), logp=np.asarray(rollout.logp, np.float32), val=np.asarray(rollout.val, np.float32),
                own=np.asarray(rollout.own, np.float32), enemy=np.asarray(rollout.enemy, np.float32), length=T,
                outcome=1. if ep['outcome'] == 'win' else (-1. if ep['outcome'] == 'loss' else 0.), seed=seed))
            count += 1
            if count % per_shard == 0:
                T = max(s['length'] for s in shard)
                def stack(key):
                    # per-beat arrays have T entries; the two health series carry one more entry after the last step
                    extra = 1 if key in ('own', 'enemy') else 0
                    return np.stack([np.pad(s[key], ((0, T + extra - len(s[key])),) + ((0, 0),) * (s[key].ndim - 1)) for s in shard])
                data = dict(x=stack('x'), mask=stack('mask'), base=stack('base'), act=stack('act'), logp=stack('logp'), val=stack('val'),
                            own=stack('own'), enemy=stack('enemy'), length=np.array([s['length'] for s in shard]),
                            outcome=np.array([s['outcome'] for s in shard]), seed=np.array([s['seed'] for s in shard]))
                target = out / ('w%02d_%d.npz' % (worker_id, count // per_shard))
                with open(target.with_suffix('.tmp'), 'wb') as f:
                    np.savez(f, **data)
                os.replace(target.with_suffix('.tmp'), target)
                shard = []


if __name__ == '__main__':
    random.seed(int(sys.argv[1]))
    main(int(sys.argv[1]), int(sys.argv[2]), float(sys.argv[3]))
