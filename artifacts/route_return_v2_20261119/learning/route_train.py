"""Run equal-budget native SMAC PPO for the two frozen route contracts."""
import argparse
from collections import Counter
import gzip
import json
from pathlib import Path
import shutil
import subprocess

import numpy as np

from route_runtime import (BASE, BASE_CHECKPOINT, BASE_POLICY, BASE_SHA, FEATURE_DIM, HERE, KIND,
                           ORIGINAL, PHASE, ROOT, RouteMatch, RoutePolicy, prior)
from outcome import label
from policy import load_json, save_json, sha
from bridge.config import load_config
from bridge.scenarios import generate_manifest, validate_manifest

SEEDS = (171, 172, 173)
ARMS = ('control', 'revised')
BUDGET = 4096
BATCH = 512
CONTRACT = HERE.parent / 'model/contract.json'
REWARD = ORIGINAL.parent / 'model/contract.json'
TRAIN_PY = ROOT / '.venv-coevolution/bin/python'


def source():
    files = [HERE / f for f in ('route_runtime.py', 'route_worker.py', 'route_train.py', 'outcome.py')]
    files.extend([ORIGINAL / 'runtime.py', ORIGINAL / 'policy.py', PHASE / 'learning/phase_runtime.py',
                  PHASE / 'routes/route_metric.py', Path(prior.__file__),
                  ROOT / 'SMAC_skills/skills/current/skills/movement_scoring.py', CONTRACT, REWARD,
                  BASE, BASE_POLICY, BASE_CHECKPOINT])
    return {str(f.relative_to(ROOT)): sha(f) for f in files}


def prepare():
    contract = load_json(CONTRACT)
    weight = contract['joint_weight']
    assert contract['status'] == 'frozen' and weight in (0., .05, .10, .20)
    penalty = {'joint_return': .5, 'survival_first': 1.}[contract['focus']]
    cfg = load_config(5, 'protoss')
    cfg['unit_balance'] = 'native'
    hashes = {}
    for seed in SEEDS:
        path = HERE / f'manifest-{seed}.json'
        manifest = generate_manifest(cfg, 140, 66013100 + (seed - 171) * 1000)
        validate_manifest(manifest)
        save_json(path, manifest)
        hashes[str(seed)] = sha(path)
    save_json(HERE / 'protocol.json', dict(budget=BUDGET, batch=BATCH, arms=ARMS, head_seeds=SEEDS,
              weights={'control': 0., 'revised': weight}, loss_weight=penalty, manifest_sha256=hashes,
              source_sha256=source(), plan='injured', initial='Fixed v8 seed 172 plus identical strong-rule prior and zero trainable residual.',
              gate='At least two legal predicted strictly lower routes before first accepted cold move; >=1 otherwise uses strong route rule, none uses reference walker. Every native legal action remains possible within head gate.',
              inputs='32 original frozen recurrent features plus four directions with five fields each: strictly improves, projected coverage known, coverage/5, contact known, clipped target margin/4. All from current team-visible state.',
              reference_prior='Eligible logits: .25*clip(raw walker logit - max legal logit,-2,0) + 1 for any improving direction + 2 for the unique strong-rule choice.',
              head='Linear(52,11), 583 parameters, initialized at zero. RNN and centralized v8 critic frozen.',
              base_reward='Original environment reward, .025 ready and .01 safety events in both PPO arms.',
              feedback='At first multi-route decision per invocation, before accepted cold move, retrospectively add w*(J-lambda*L). J requires own first move accepted, displaced, same visible enemy roster and exposure drop, then later accepted bound attack with reset and survival. L capped change in owner effective HP fraction at exit, death=1. At unclosed batch/time horizon no bonus; later opportunities in the same invocation never relabeled as first.',
              optimizer='Clipped PPO .2, .01 entropy, 6 full eligible-row epochs per 512 native steps, Adam .01, eps 1e-5, grad norm .5. GAE .99/.95, within option and batch.'))


def run(seed, arm):
    protocol = load_json(HERE / 'protocol.json')
    assert protocol['source_sha256'] == source()
    manifest_file = HERE / f'manifest-{seed}.json'
    assert sha(manifest_file) == protocol['manifest_sha256'][str(seed)]
    manifest = load_json(manifest_file)
    validate_manifest(manifest)
    out = HERE / arm / f'seed-{seed}'
    out.mkdir(parents=True, exist_ok=False)
    for name in ('checkpoints', 'batches', 'replays'):
        (out / name).mkdir()
    worker = subprocess.Popen([str(TRAIN_PY), '-u', str(HERE / 'route_worker.py')], stdin=subprocess.PIPE,
                              stdout=subprocess.PIPE, text=True, bufsize=1)

    def rpc(op, **kwargs):
        worker.stdin.write(json.dumps(dict(op=op, **kwargs)) + '\n')
        worker.stdin.flush()
        line = worker.stdout.readline()
        if not line:
            raise RuntimeError(f'Learner stopped: {worker.poll()}')
        return json.loads(line)

    episodes, updates = [], []
    counts = Counter()
    coefficient = protocol['weights'][arm]
    rng = np.random.default_rng(seed)
    initial = out / 'checkpoints/v0.json'
    first_observed_key = None
    match = None
    try:
        rpc('init', seed=seed, path=str(initial), base_checkpoint=str(BASE_CHECKPOINT), base_sha256=BASE_SHA,
            kind=KIND, features=FEATURE_DIM)
        policy = RoutePolicy.load(initial)
        assert not policy.weight.any() and not policy.bias.any()
        with gzip.open(out / 'events.jsonl.gz', 'xt') as events, (out / 'episodes.jsonl').open('x') as ep_log:
            for b in range(BUDGET // BATCH):
                batch = []
                for local in range(BATCH):
                    step = b * BATCH + local + 1
                    if match is None:
                        scenario = manifest['episodes'][len(episodes)]
                        match = RouteMatch(scenario, manifest['env_args'], out / 'replays', load_json(REWARD), policy,
                                           plan='injured', rng_seed=rng)
                    row, token = match.step(deterministic=False)
                    episode = len(episodes) + 1
                    row.update(episode=episode, env_step=step, head_version=b)
                    events.write(json.dumps(row, separators=(',', ':'), allow_nan=False) + '\n')
                    if token is not None:
                        controlled = row['trainable_competition']
                        key = (episode, row['invocation'])
                        first = controlled and first_observed_key != key
                        if first:
                            first_observed_key = key
                        route = row['route'] or {}
                        physical = bool(route.get('move_accepted') and route['displaced'] and route['same_roster_observed_lower'])
                        explicit = bool(row['bound_attack_reset'] and row['native_submissions'][row['owner']] == 'accepted')
                        token.update(env_step=step, episode=episode, first_competition=first,
                                     hp_ratio_before=row['owner_hp_before'], hp_ratio_after=row['owner_hp_after'],
                                     alive_after=row['owner_alive_after'], explicit_return=explicit,
                                     physical_drop=physical, window_end=row['option_end'])
                        batch.append(token)
                        counts['option'] += 1
                        counts['competitive'] += controlled
                        counts['first_competition'] += first
                        counts['immediate_return'] += row['return_eligible']
                        counts['fixed_single_route'] += row['route_eligible'] and not controlled
                        counts['diverged_from_strong'] += controlled and row['owner_action'] != row['route_rule_choice']
                    if match.done or step == BUDGET:
                        result = match.finish(out / 'replays' / f'{episode:03}.SC2Replay')
                        episodes.append(result)
                        ep_log.write(json.dumps(result, allow_nan=False) + '\n')
                        ep_log.flush()
                        match = None
                counts.update(label(batch, protocol['loss_weight']))
                rollout = out / 'batches' / f'b{b + 1}.jsonl'
                with rollout.open('x') as f:
                    for token in batch:
                        f.write(json.dumps(token, separators=(',', ':'), allow_nan=False) + '\n')
                path = out / 'checkpoints' / f'v{b + 1}.json'
                stats = rpc('update', batch=str(rollout), coefficient=coefficient, path=str(path))
                stats.update(arm=arm, seed=seed, env_steps=(b + 1) * BATCH, rollout_sha256=sha(rollout),
                             head_sha256=sha(path), parent_head_sha256=sha(out / 'checkpoints' / f'v{b}.json'))
                save_json(out / 'batches' / f'update-{b + 1}.json', stats)
                updates.append(stats)
                print(json.dumps(stats), flush=True)
                updated = RoutePolicy.load(path)
                updated.base = policy.base
                policy = updated
                if match is not None:
                    match.policy = policy
        worker.stdin.close()
        if worker.wait():
            raise RuntimeError('Learner process exit')
        shutil.copyfile(path, out / 'policy.json')
        summary = dict(status='complete', seed=seed, arm=arm, environment_steps=sum(e['steps'] for e in episodes),
                       option_steps=counts['option'], episodes=len(episodes), n_updates=len(updates),
                       completed_episodes=sum(e['complete'] for e in episodes), weights=coefficient,
                       optimizer_steps=sum(u['optimizer_steps'] for u in updates), phase_counts=dict(counts),
                       base_policy_sha256=BASE_SHA, initial_head_sha256=sha(initial), final_head_sha256=sha(out / 'policy.json'),
                       protocol_sha256=sha(HERE / 'protocol.json'), updates=updates)
        assert summary['environment_steps'] == BUDGET
        save_json(out / 'summary.json', summary)
    finally:
        if match is not None:
            match.close()
        if worker.poll() is None:
            worker.terminate()
            worker.wait()


if __name__ == '__main__':
    p = argparse.ArgumentParser()
    p.add_argument('stage', choices=('prepare', 'run'))
    p.add_argument('--arm', choices=ARMS)
    p.add_argument('--seed', type=int, choices=SEEDS)
    args = p.parse_args()
    if args.stage == 'prepare':
        prepare()
    else:
        run(args.seed, args.arm)
