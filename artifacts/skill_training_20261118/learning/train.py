"""Generate frozen training manifests, then run paired PPO with independent SC2 processes."""
import argparse
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
from runtime import HERE, ROOT, BASE, Match
from bridge.config import load_config
from bridge.scenarios import generate_manifest, validate_manifest
from policy import Policy, features, load_json, save_json, sha

BUDGET = 2048
BATCH = 256
SEEDS = (171,172,173)
CONTRACT = HERE.parent/'model/contract.json'
TRAIN_PY = ROOT/'.venv-coevolution/bin/python'
SOURCE = ('runtime.py','train.py','worker.py','policy.py')
def prepare():
    assert load_json(CONTRACT)['authorized']
    config = load_config(5,'protoss')
    config['unit_balance'] = 'native'
    for seed in SEEDS:
        manifest = generate_manifest(config,128,23110100+1000*(seed-171))
        validate_manifest(manifest)
        save_json(HERE/f'manifest-{seed}.json',manifest)
    save_json(HERE/'protocol.json',dict(budget=BUDGET,batch=BATCH,seeds=SEEDS,
        contract_sha256=sha(CONTRACT),baseline_plan_sha256=sha(BASE),
        source_sha256={f:sha(HERE/f) for f in SOURCE},
        manifest_sha256={str(s):sha(HERE/f'manifest-{s}.json') for s in SEEDS},
        actor='32-unit tanh RNNCell with local observation, target message, elapsed option steps, own health, cooldown and last action',
        critic='centralized MLP with SMAC state and legal goal fields; actor inference never evaluates critic',
        learner='clipped PPO, on-policy owner action samples, sequence BPTT, GAE, gamma=.99 lambda=.95 clip=.2 6 full-batch epochs, Adam 0.002',
        initial='shared seeded random actor+critic for each same-seed pair; no pretraining',
        reward='SMAC reward on active option steps plus weighted ready opportunity and safety components. No post-handoff return.',
        evaluation='deterministic separate native games, option hidden resets per invocation; control has identical environment step budget, routing, policy inputs and team reward',
        history_scope='previous task/reward/weights unchanged'))

def run(seed,arm):
    protocol = load_json(HERE/'protocol.json')
    assert all(sha(HERE/f)==v for f,v in protocol['source_sha256'].items())
    assert sha(CONTRACT)==protocol['contract_sha256'] and sha(BASE)==protocol['baseline_plan_sha256']
    contract = load_json(CONTRACT)
    assert contract['authorized'] and contract['decision']=='train_pilot' and contract['skill_id']=='stalker_cooldown_return'
    assert all(contract[k] in (0,.01,.025,.05) for k in ('weight_ready','weight_safety'))
    if arm=='control':
        contract = dict(contract,weight_ready=0.,weight_safety=0.)
    manifest = load_json(HERE/f'manifest-{seed}.json')
    validate_manifest(manifest)
    out = HERE/arm/f'seed-{seed}'
    out.mkdir(parents=True,exist_ok=False)
    for dirname in ('replays','checkpoints','batches'):
        (out/dirname).mkdir()
    envvars = dict(os.environ,OMP_NUM_THREADS='1',OPENBLAS_NUM_THREADS='1',MKL_NUM_THREADS='1')
    learner = subprocess.Popen([str(TRAIN_PY),'-u',str(HERE/'worker.py')],env=envvars,stdin=subprocess.PIPE,
                               stdout=subprocess.PIPE,text=True,bufsize=1)
    def call(msg):
        learner.stdin.write(json.dumps(msg)+'\n')
        learner.stdin.flush()
        response = learner.stdout.readline()
        if not response:
            raise RuntimeError(f'Learner terminated, code={learner.poll()}')
        return json.loads(response)
    rng = __import__('numpy').random.default_rng(seed)
    match = policy = None
    eps,updates = [],[]
    try:
        with (out/'events.jsonl').open('x') as events, (out/'episodes.jsonl').open('x') as episode_log:
            for b in range(BUDGET//BATCH):
                rows = []
                recent = 0
                for t in range(BATCH):
                    if match is None:
                        # Constructing Match loads native scene before dimensions are known.
                        match = Match(manifest['episodes'][len(eps)],manifest['env_args'],out/'replays',contract,
                                      policy,plan='old' if policy is not None else 'rule',rng_seed=rng)
                        if policy is None:
                            x, s = features(match.env,match.payload,0,0,0,[0]*5)
                            path = out/'checkpoints/v0.json'
                            call(dict(op='init',seed=seed,obs_size=len(x),state_size=len(s),path=str(path)))
                            policy = Policy.load(path)
                            match.policy,match.plan = policy,'old'
                    row, token = match.step(deterministic=False)
                    row.update(episode=len(eps)+1,env_step=b*BATCH+t+1,version=b)
                    events.write(json.dumps(row,separators=(',',':'),allow_nan=False)+'\n')
                    if token:
                        token['env_step'] = row['env_step']
                        rows.append(token)
                        recent = len(rows)
                    if match.done or row['env_step']==BUDGET:
                        episode = match.finish(out/'replays'/f'{len(eps)+1:03d}.SC2Replay')
                        eps.append(episode)
                        episode_log.write(json.dumps(episode,separators=(',',':'))+'\n')
                        episode_log.flush()
                        match = None
                assert recent>0
                batch = out/'batches'/f'b{b+1}.jsonl'
                with batch.open('x') as stream:
                    for row in rows:
                        stream.write(json.dumps(row,separators=(',',':'),allow_nan=False)+'\n')
                destination = out/'checkpoints'/f'v{b+1}.json'
                stats = call(dict(op='update',rollout=str(batch),path=str(destination)))
                stats.update(env_steps=(b+1)*BATCH,rollout_sha256=sha(batch),policy_sha256=sha(destination),
                             parent_sha256=sha(out/'checkpoints'/f'v{b}.json'),seed=seed,arm=arm)
                save_json(out/'batches'/f'update-{b+1}.json',stats)
                print(json.dumps(stats),flush=True)
                updates.append(stats)
                # Fixed rollout segments detach recurrent memory when weights change.
                hidden = policy.hidden.copy()
                policy = Policy.load(destination)
                policy.hidden = hidden
                if match is not None:
                    match.policy = policy
                events.flush()
        learner.stdin.close()
        if learner.wait()!=0:
            raise RuntimeError('Nonzero learner exit')
        shutil.copyfile(destination,out/'policy.json')
        save_json(out/'summary.json',dict(status='complete',seed=seed,arm=arm,
            initial_policy_sha256=sha(out/'checkpoints/v0.json'),final_policy_sha256=sha(out/'policy.json'),
            env_steps=sum(e['steps'] for e in eps),episodes=len(eps),complete_episodes=sum(e['complete'] for e in eps),
            option_steps=sum(i['option_steps'] for i in updates),updates=updates,weights={
                k:contract[k] for k in ('weight_ready','weight_safety')},protocol_sha256=sha(HERE/'protocol.json')))
    finally:
        if match is not None:
            match.close()
        if learner.poll() is None:
            learner.terminate()
            learner.wait()

if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('action',choices=('prepare','run'))
    p.add_argument('--seed',type=int,choices=SEEDS)
    p.add_argument('--arm',choices=('guided','control'))
    args=p.parse_args()
    if args.action=='prepare':
        prepare()
    else:
        run(args.seed,args.arm)
