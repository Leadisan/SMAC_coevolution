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

from phase_runtime import BASE, BASE_CHECKPOINT, BASE_POLICY, BASE_SHA, HERE, ORIGINAL, ROOT, PhaseMatch, PhasePolicy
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
    files = [HERE/x for x in ('phase_runtime.py','phase_worker.py','phase_train.py')]
    files += [ORIGINAL/x for x in ('runtime.py','policy.py')]
    files.extend((CONTRACT,REWARD,BASE,BASE_POLICY,BASE_CHECKPOINT))
    return {str(p.relative_to(ROOT)):sha(p) for p in files}


def prepare():
    contract = load_json(CONTRACT)
    coefficient = contract['return_ce_weight']
    assert contract['status']=='frozen' and contract['base_sha256']==BASE_SHA and .025<=coefficient<=.2
    cfg = load_config(5,'protoss')
    cfg['unit_balance'] = 'native'
    hashes = {}
    for seed in SEEDS:
        manifests = generate_manifest(cfg,140,35110101+(seed-171)*1000)
        validate_manifest(manifests)
        path = HERE/MANIFEST.format(seed)
        save_json(path,manifests)
        hashes[str(seed)] = sha(path)
    save_json(HERE/'protocol.json',dict(budget=BUDGET,batch=BATCH,n_updates=BUDGET//BATCH,head_seeds=SEEDS,
        arms=ARMS,weights={'control':0.,'revised':coefficient},plan='injured',manifest_sha256=hashes,
        source_sha256=source(),base_policy_sha256=BASE_SHA,base_seed=172,
        base_selection='Only guided v8 172 exhibited cooldown moves in prior development. Fixed before this training; three head trials on one base.',
        guard='Strictly earlier native-accepted legal cardinal move while owner_cd>8 in same bound invocation, then current owner_cd<=8 and bound attack currently legal. Reusable until option exit under original four-step contract.',
        data='Native on-policy eligible decisions only; greedy original v8 everywhere else. Same ordered scene manifest and RNG seed within each paired arm. P1 injury gate.',
        head='Zero-initialized Linear(32,12) on frozen post-observation recurrent hidden: residual per native action plus residual for currently bound legal attack. All original legal actions preserved.',
        optimizer='Adam lr .01 eps 1e-5, gradient norm .5, 6 full eligible-row epochs per 512 env steps, equal across arms. Empty batch skips both gradient and optimizer state change.',
        reward='Original team step reward + .025 ready component + .01 safety component. Original frozen v8 centralized critic. GAE .99/.95 accumulates every active option transition, including intervening frozen decisions, terminates at option exit; bootstrap on native time/batch limit. No cross-invocation or cross-episode trace.',
        objective='clipped PPO .2, entropy .01; PPO and CE weights only affect residual on eligible rows. Final checkpoint selected by fixed 4096-step budget.',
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
    worker = subprocess.Popen([str(TRAIN_PY),'-u',str(HERE/'phase_worker.py')],stdin=subprocess.PIPE,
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
        policy = PhasePolicy.load(initial)
        assert not policy.weight.any() and not policy.bias.any()
        with gzip.open(out/'events.jsonl.gz','xt') as events,(out/'episodes.jsonl').open('x') as episode_log:
            for b in range(BUDGET//BATCH):
                rows = []
                for local in range(BATCH):
                    step = b*BATCH+local+1
                    if match is None:
                        scene = manifest['episodes'][len(episodes)]
                        match = PhaseMatch(scene,manifest['env_args'],out/'replays',load_json(REWARD),policy,
                                           plan=protocol['plan'],rng_seed=rng)
                    row, token = match.step(deterministic=False)
                    row.update(episode=len(episodes)+1,env_step=step,head_version=b)
                    events.write(json.dumps(row,separators=(',',':'),allow_nan=False)+'\n')
                    if token is not None:
                        assert row['phase_eligible']==row['phase_used']
                        if row['phase_eligible']:
                            counts['eligible']+=1
                            counts['eligible_bound_chosen']+=row['owner_action']==row['bound_target_action']
                        else:
                            assert row['owner_action']==row['parent_owner_action']
                            counts['parent_used']+=1
                        if b==0:
                            assert row['parent_bound_probability']==row['final_bound_probability']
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
                updated = PhasePolicy.load(path)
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
