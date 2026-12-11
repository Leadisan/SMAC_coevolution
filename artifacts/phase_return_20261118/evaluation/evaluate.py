"""Run the same native episode for each frozen actor/schedule, keeping failed attempts."""
import argparse
import concurrent.futures
import hashlib
import json
import os
import subprocess
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

HERE = Path(__file__).resolve().parent
STUDY = HERE.parent
ROOT = HERE.parents[2]
PREVIOUS = ROOT / 'artifacts/skill_training_20261118'
LEARNING = STUDY / 'learning'
INFERENCE = PREVIOUS / 'learning'
CONTRACT = PREVIOUS / 'model/contract.json'
NATIVE = ROOT / 'SMAC_skills/sc2_skill_adapter/.venv/bin/python'
ADAPTER = ROOT / 'SMAC_skills/sc2_skill_adapter'
sys.path[:0] = [str(INFERENCE), str(STUDY), str(ROOT), str(ADAPTER)]
from prepare import read, sha, write, actor_seeds
sys.path[:0] = [str(LEARNING), str(STUDY/'routes')]


def parse_arm(arm):
    if arm == 'rule':
        return 'rule', None
    plan, kind, seed = arm.split('_')
    assert plan in ('old', 'injured') and kind in ('parent', 'control', 'revised') and int(seed) in (171, 172, 173)
    if kind == 'parent':
        assert int(seed)==172
        return plan, INFERENCE / 'guided' / ('seed-' + seed) / 'checkpoints/v8.json'
    return plan, LEARNING / kind / ('seed-' + seed) / 'policy.json'


def arms():
    return ['rule'] + [f'{plan}_{kind}_{seed}' for plan in ('injured', 'old')
                       for kind in ('parent', 'control', 'revised') for seed in actor_seeds(kind)]


def deployment_frozen():
    receipt = STUDY / 'model/deploy/frozen.json'
    return receipt.is_file() and read(receipt).get('status') == 'frozen'


def freeze_checkpoints(kind):
    checks = {}
    for seed in actor_seeds(kind):
        _, path = parse_arm(f'injured_{kind}_{seed}')
        checks[str(seed)] = sha(path)
    write(HERE/f'checkpoints_{kind}.json', checks)


def trial_dir(split, arm, scene):
    return HERE / 'games' / split / arm / f'scene-{scene:03d}'


def source_freeze():
    source_paths = [HERE/'evaluate.py', HERE/'protocol.json', INFERENCE/'runtime.py', INFERENCE/'policy.py', HERE/'prepare.py']
    source_paths.extend([LEARNING/'phase_runtime.py', STUDY/'routes/route_metric.py',
                         ROOT/'artifacts/cover_feedback_v2_20261118/analysis/audit.py',
                         ROOT/'SMAC_skills/skills/current/skills/movement_scoring.py', CONTRACT, ROOT/'artifacts/coevolution_start_v2_20261116/plans/initial.json',
                         ROOT/'smacv2/smacv2/env/starcraft2/maps/smac_maps.py',
                         ROOT/'smacv2/smacv2/env/starcraft2/maps/SMAC_Maps/32x32_flat.SC2Map'])
    from hierarchical_coevolution.study import execution_sources
    frozen = execution_sources()
    frozen.update({str(p.relative_to(ROOT)): sha(p) for p in source_paths})
    return frozen


def verify_replay(replay, steps):
    from mpyq import MPQArchive
    from s2protocol import versions
    archive = MPQArchive(str(replay))
    meta = json.loads(archive.read_file('replay.gamemetadata.json'))
    header = versions.latest().decode_replay_header(archive.header['user_data_header']['content'])
    loops = header['m_elapsedGameLoops']
    assert meta['GameVersion'] == '4.10.0.75689' and header['m_version']['m_baseBuild'] == 75689
    assert loops == 2 + 8 * steps and archive.read_file('replay.game.events'), (loops, steps)
    tracker = list(versions.build(75689).decode_replay_tracker_events(archive.read_file('replay.tracker.events')))
    assert tracker
    return {'game_version': meta['GameVersion'], 'game_loops': loops, 'physical_map': meta['MapName'],
            'tracker_events': len(tracker), 'replay_bytes': replay.stat().st_size,
            'replay_sha256': sha(replay)}


def run_one(split, arm, scene, output):
    import gzip
    from phase_runtime import PhaseMatch, PhasePolicy
    from route_metric import route_decision
    from bridge.scenarios import validate_manifest
    from bridge import runner
    manifest_path = HERE/f'{split}_manifest.json'
    protocol = read(HERE/'protocol.json')
    assert sha(manifest_path) == protocol['splits'][split]['file_sha256']
    manifest = read(manifest_path)
    validate_manifest(manifest)
    scenario = manifest['episodes'][scene-1]
    plan, policy_path = parse_arm(arm)
    if split == 'fresh':
        assert deployment_frozen()
    if policy_path:
        lib = arm.split('_')[1]
        assert sha(policy_path) == read(HERE / f'checkpoints_{lib}.json')[arm.split('_')[2]]
    policy = None if plan == 'rule' else (PhasePolicy.parent() if lib=='parent' else PhasePolicy.load(policy_path))
    frozen = read(HERE/'execution_freeze.json')
    for file, expected in frozen.items():
        assert sha(ROOT/file) == expected, file
    contract_path = CONTRACT
    contract = read(contract_path)
    output.mkdir(exist_ok=True, parents=True)
    trajectory = output/'trajectory.jsonl.gz'
    replay = output/'episode.SC2Replay'
    match = PhaseMatch(scenario, manifest['env_args'], output, contract, policy, plan=plan,
                  rng_seed=scenario['sc2_seed'])
    initial_digest = runner.initial_state_digest(match.env)
    rows = 0
    try:
        with gzip.open(trajectory,'xt',encoding='utf-8') as f:
            while not match.done:
                before = match.payload
                row, _ = match.step(deterministic=True)
                row['route'] = None if plan=='rule' else route_decision(before, match.payload, row)
                rows += 1
                f.write(json.dumps(row, separators=(',',':'),allow_nan=False)+'\n')
        episode = match.finish(replay)
        archive = verify_replay(replay, rows)
        write(output/'result.json', {
            'status':'complete', 'split':split, 'arm':arm, 'scene':scene, 'steps':rows,
            'scenario_sha256':scenario['sha256'], 'sc2_seed':scenario['sc2_seed'],
            'initial_state_sha256':initial_digest, 'policy_sha256':sha(policy_path) if policy_path else None,
            'trajectory_sha256':sha(trajectory), 'contract_sha256':sha(contract_path),
            'execution_freeze_sha256':sha(HERE/'execution_freeze.json'),
            'episode':episode, 'archive':archive})
    finally:
        match.close()


def dispatch(job):
    split, arm, scene = job
    trial = trial_dir(split, arm, scene)
    if (trial/'completed.json').exists():
        return (split, arm, scene, 'cached')
    trial.mkdir(parents=True,exist_ok=True)
    for retry in range(2):
        attempt = 1
        while (trial/f'attempt-{attempt}').exists():
            attempt += 1
        path = trial/f'attempt-{attempt}'
        path.mkdir()
        args = [str(NATIVE),'-u',str(HERE/'evaluate.py'),'one',split,arm,str(scene),str(path)]
        env = dict(os.environ, OPENBLAS_NUM_THREADS='1', OMP_NUM_THREADS='1', MKL_NUM_THREADS='1',
                   SC2PATH=str(ROOT/'StarCraftII'), PYTHONDONTWRITEBYTECODE='1')
        with (path/'process.log').open('x') as log:
            proc = subprocess.run(args, cwd=ROOT, env=env, stdout=log, stderr=subprocess.STDOUT)
        write(path/'exit.json', {'returncode':proc.returncode,'finished_utc':datetime.now(timezone.utc).isoformat()})
        if proc.returncode == 0 and (path/'result.json').exists():
            write(trial/'completed.json',{'attempt':attempt,'result_sha256':sha(path/'result.json')})
            return (split, arm, scene, 'complete')
        # Retry a native transport failure. Preserve code/contract errors for repair before resuming.
        logtail=(path/'process.log').read_text(errors='replace')[-3500:]
        if retry or not any(t in logtail.lower() for t in ('connection','websocket','port','timeout')):
            return (split, arm, scene, 'failed')


def batch(args):
    splits = ['development','fresh'] if args.split=='both' else [args.split]
    chosen = arms() if args.arms=='all' else args.arms.split(',')
    for arm in chosen:
        plan,path=parse_arm(arm)
        if path and not path.is_file():
            raise FileNotFoundError(path)
    scenarios = {s:len(read(HERE/f'{s}_manifest.json')['episodes']) for s in splits}
    jobs=[(s,a,i) for s in splits for i in range(1,scenarios[s]+1) for a in chosen]
    with concurrent.futures.ThreadPoolExecutor(max_workers=args.workers) as pool:
        futures = [pool.submit(dispatch,j) for j in jobs]
        for f in concurrent.futures.as_completed(futures):
            s,a,i,state=f.result()
            print(f'{s} {a} scene {i} {state}',flush=True)
            if state=='failed':
                for p in futures:
                    p.cancel()
                raise RuntimeError(f'failed {s}/{a}/{i}')


if __name__=='__main__':
    p=argparse.ArgumentParser()
    sub=p.add_subparsers(dest='op',required=True)
    sub.add_parser('freeze')
    cp=sub.add_parser('freeze-checkpoints'); cp.add_argument('kind',choices=('parent','revised','control'))
    b=sub.add_parser('batch')
    b.add_argument('split', choices=('development','fresh','both'))
    b.add_argument('--arms',default='all')
    b.add_argument('--workers',type=int,default=12)
    o=sub.add_parser('one')
    o.add_argument('split'); o.add_argument('arm'); o.add_argument('scene',type=int); o.add_argument('output',type=Path)
    args=p.parse_args()
    if args.op=='one':
        run_one(args.split,args.arm,args.scene,args.output)
    elif args.op=='freeze-checkpoints':
        freeze_checkpoints(args.kind)
    elif args.op=='freeze':
        write(HERE/'execution_freeze.json',source_freeze())
    else:
        batch(args)
