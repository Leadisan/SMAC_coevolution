"""Frozen manifests, matched training contracts and six independent native SC2 streams."""
import argparse
from collections import Counter
import gzip
import json
import os
from pathlib import Path
import shutil
import subprocess

import numpy as np

from route_runtime import BASE, BASE_CHECKPOINT, BASE_POLICY, BASE_SHA, HERE, ORIGINAL, ROOT, PHASE, RouteMatch, RoutePolicy, prior
from policy import load_json, save_json, sha
from bridge.config import load_config
from bridge.scenarios import generate_manifest, validate_manifest

SEEDS = (171,172,173)
ARMS = ('control','revised')
BUDGET = 4096
BATCH = 512
CONTRACT = HERE.parent/'model/contract.json'
REWARD = ORIGINAL.parent/'model/contract.json'
TRAIN_PY = ROOT/'.venv-coevolution/bin/python'
MANIFEST = 'manifest-{}.json'


def source():
    files = [HERE/x for x in ('route_runtime.py','route_worker.py','route_train.py')]
    files += [ORIGINAL/x for x in ('runtime.py','policy.py')]
    files += [PHASE/'learning/phase_runtime.py', PHASE/'routes/route_metric.py', Path(prior.__file__),ROOT/'SMAC_skills/skills/current/skills/movement_scoring.py']
    files.extend((CONTRACT,REWARD,BASE,BASE_POLICY,BASE_CHECKPOINT))
    return {str(p.relative_to(ROOT)):sha(p) for p in files}


def prepare():
    contract = load_json(CONTRACT)
    coefficient = contract['route_weight']
    assert contract['status']=='frozen' and .025<=coefficient<=.2
    cfg = load_config(5,'protoss')
    cfg['unit_balance'] = 'native'
    hashes = {}
    for seed in SEEDS:
        manifests = generate_manifest(cfg,140,45116101+(seed-171)*1000)
        validate_manifest(manifests)
        path = HERE/MANIFEST.format(seed)
        save_json(path,manifests)
        hashes[str(seed)] = sha(path)
    save_json(HERE/'protocol.json',dict(budget=BUDGET,batch=BATCH,n_updates=BUDGET//BATCH,head_seeds=SEEDS,
        arms=ARMS,weights={'control':0.,'revised':coefficient},plan='injured',manifest_sha256=hashes,
        source_sha256=source(),base_policy_sha256=BASE_SHA,base_seed=172,
        base_selection='Only guided v8 172 exhibited cooldown moves in prior development. Fixed before this training; three head trials on one base.',
        guard='Before first native-accepted cold movement of same invocation, current owner cooldown >8, and at least one strictly lower projected visible weapon-range count among legal cardinal steps. The gate remains open after a Stop if still eligible.',
        data='Native on-policy eligible decisions only; greedy original v8 everywhere else except deterministic immediate return to a bound target when pre-existing return guard permits. Same ordered scene manifest and RNG seed within each paired arm. P1 injury gate.',
        head='Zero-initialized Linear(36,12): frozen post-observation recurrent hidden 32 plus four public binary improving-route flags. One residual per legal native action and one additional shared offset for the set of improving directions. Both trainable arms use identical inputs and capacity.',
        optimizer='Adam lr .01 eps 1e-5, gradient norm .5, 6 full eligible-row epochs per 512 env steps, equal across arms. Empty batch skips both gradient and optimizer state change.',
        reward='Original team step reward + .025 ready component + .01 safety component. Original frozen v8 centralized critic. GAE .99/.95 accumulates every active option transition, including intervening frozen decisions, terminates at option exit; bootstrap on native time/batch limit. No cross-invocation or cross-episode trace.',
        objective='clipped PPO .2, entropy .01; optional -log(sum of all improving direction probabilities). No reward for movement; all original legal actions retained. Final checkpoint selected by fixed 4096-step budget.',
        parent_state='Original v8 RNN always advances on actual observation and executed previous action, resets only as original at invocation start. Residual cannot update hidden or critic.'))


def run(seed,arm):
    protocol = load_json(HERE/'protocol.json')
    assert source()==protocol['source_sha256']
    manifest_path = HERE/MANIFEST.format(seed)
    assert sha(manifest_path)==protocol['manifest_sha256'][str(seed)]
    manifest = load_json(manifest_path)
    validate_manifest(manifest)
    out = HERE/arm/f'seed-{seed}'
    out.mkdir(parents=True,exist_ok=False)
    for d in ('checkpoints','batches','replays'):
        (out/d).mkdir()
    worker = subprocess.Popen([str(TRAIN_PY),'-u',str(HERE/'route_worker.py')],stdin=subprocess.PIPE,
                               stdout=subprocess.PIPE,text=True,bufsize=1)
    def rpc(op, **kwargs):
        worker.stdin.write(json.dumps(dict(op=op,**kwargs))+'\n')
        worker.stdin.flush()
        line = worker.stdout.readline()
        if not line:
            raise RuntimeError(f'Learner stopped: {worker.poll()}')
        return json.loads(line)
    match = None
    episodes, updates = [], []
    counts = Counter()
    initial = out/'checkpoints/v0.json'
    coefficient = protocol['weights'][arm]
    rng = np.random.default_rng(seed)
    try:
        rpc('init',seed=seed,path=str(initial),base_checkpoint=str(BASE_CHECKPOINT),base_sha256=BASE_SHA)
        policy = RoutePolicy.load(initial)
        assert not policy.weight.any() and not policy.bias.any()
        with gzip.open(out/'events.jsonl.gz','xt') as events,(out/'episodes.jsonl').open('x') as episode_log:
            for b in range(BUDGET//BATCH):
                rows = []
                for local in range(BATCH):
                    step = b*BATCH+local+1
                    if match is None:
                        scene = manifest['episodes'][len(episodes)]
                        match = RouteMatch(scene,manifest['env_args'],out/'replays',load_json(REWARD),policy,
                                           plan=protocol['plan'],rng_seed=rng)
                    row, token = match.step(deterministic=False)
                    row.update(episode=len(episodes)+1,env_step=step,head_version=b)
                    events.write(json.dumps(row,separators=(',',':'),allow_nan=False)+'\n')
                    if token is not None:
                        assert row['route_eligible']==row['route_used']
                        if row['route_eligible']:
                            counts['eligible']+=1
                            counts['eligible_lower_chosen']+=row['owner_action'] in row['route_lower_moves']
                        else:
                            assert row['owner_action']==row['owner_reference_action']
                            counts['fixed_reference_steps']+=1
                        counts['immediate_return_steps']+=row['return_eligible']
                        if row['route_phase_pre_move'] and row['route']:
                            route=row['route']
                            if not route['legal_moves']:
                                counts['pre_move_no_legal']+=1
                            elif route['has_lower_route'] is None:
                                counts['pre_move_unknown']+=1
                            elif not route['has_lower_route']:
                                counts['pre_move_no_improving']+=1
                            counts['selected_lower_confirmed_displacement']+=bool(route['lower_move_accepted'] and route['displaced'])
                            counts['selected_lower_observed_lower']+=bool(route['lower_move_accepted'] and route['same_roster_observed_lower'])
                            counts['selected_lower_observed_unknown']+=bool(route['lower_move_accepted'] and route['same_roster_observed_lower'] is None)
                        token.update(env_step=step,episode=row['episode'])
                        rows.append(token)
                    if match.done or step==BUDGET:
                        episode=match.finish(out/'replays'/f'{len(episodes)+1:03d}.SC2Replay')
                        episodes.append(episode)
                        episode_log.write(json.dumps(episode,allow_nan=False)+'\n')
                        episode_log.flush()
                        match=None
                batch=out/'batches'/f'b{b+1}.jsonl'
                with batch.open('x') as f:
                    for row in rows:
                        f.write(json.dumps(row,separators=(',',':'),allow_nan=False)+'\n')
                path=out/'checkpoints'/f'v{b+1}.json'
                stats=rpc('update',batch=str(batch),coefficient=coefficient,path=str(path))
                stats.update(arm=arm,seed=seed,env_steps=(b+1)*BATCH,rollout_sha256=sha(batch),
                             head_sha256=sha(path),parent_head_sha256=sha(out/'checkpoints'/f'v{b}.json'))
                save_json(out/'batches'/f'update-{b+1}.json',stats)
                updates.append(stats)
                print(json.dumps(stats),flush=True)
                updated = RoutePolicy.load(path)
                # The head switches at the rollout boundary; the RNN instance and its state persist.
                updated.base = policy.base
                policy=updated
                if match is not None:
                    match.policy=policy
        worker.stdin.close()
        if worker.wait():
            raise RuntimeError('Learner process exit')
        shutil.copyfile(path,out/'policy.json')
        summary = dict(status='complete',seed=seed,arm=arm,environment_steps=sum(e['steps'] for e in episodes),
             option_steps=sum(u['option_steps'] for u in updates),n_updates=len(updates),
             optimizer_steps=sum(u['optimizer_steps'] for u in updates),episodes=len(episodes),
             completed_episodes=sum(e['complete'] for e in episodes),weights=coefficient,
             phase_counts=dict(counts),base_policy_sha256=sha(BASE_POLICY),initial_head_sha256=sha(initial),
             final_head_sha256=sha(out/'policy.json'),protocol_sha256=sha(HERE/'protocol.json'),updates=updates)
        assert summary['environment_steps']==BUDGET
        save_json(out/'summary.json',summary)
    finally:
        if match is not None:
            match.close()
        if worker.poll() is None:
            worker.terminate()
            worker.wait()

if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('stage',choices=('prepare','run'))
    parser.add_argument('--seed',type=int,choices=SEEDS)
    parser.add_argument('--arm',choices=ARMS)
    a=parser.parse_args()
    if a.stage=='prepare':
        prepare()
    else:
        run(a.seed,a.arm)
