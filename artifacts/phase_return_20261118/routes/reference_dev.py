"""Replay the fixed moving parent on the eight previous development scenarios."""
import argparse
import concurrent.futures
import gzip
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys

from route_metric import route_decision

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
OLD = ROOT / 'artifacts/skill_retrain_v2_20261118/eval'
BASE = ROOT / 'artifacts/skill_training_20261118'
PYTHON = ROOT / 'SMAC_skills/sc2_skill_adapter/.venv/bin/python'


def read(p):
    return json.loads(p.read_text())


def digest(p):
    return hashlib.sha256(p.read_bytes()).hexdigest()


def play(i):
    sys.path.insert(0, str(BASE / 'learning'))
    from runtime import Match
    from policy import Policy
    olddir = OLD / f'games/development/injured_parent_172/scene-{i:03d}'
    rec = read(olddir / 'completed.json')
    p = olddir / f"attempt-{rec['attempt']}"
    assert digest(p / 'result.json') == rec['result_sha256'] and read(p / 'exit.json')['returncode'] == 0
    result = read(p / 'result.json')
    assert digest(p / 'trajectory.jsonl.gz') == result['trajectory_sha256']
    with gzip.open(p / 'trajectory.jsonl.gz', 'rt') as g:
        original = [json.loads(line) for line in g]
    manifest = read(OLD / 'development_manifest.json')
    scenario = manifest['episodes'][i-1]
    assert scenario['sha256'] == result['scenario_sha256']
    ckpt = BASE / 'learning/guided/seed-172/checkpoints/v8.json'
    assert digest(ckpt) == result['policy_sha256']
    out = HERE / 'reference_development' / f'scene-{i:03d}'
    out.mkdir(parents=True, exist_ok=True)
    match = Match(scenario, manifest['env_args'], out, read(BASE / 'model/contract.json'),
                  Policy.load(ckpt), plan='injured', rng_seed=scenario['sc2_seed'])
    rows = []
    try:
        for src in original:
            before = match.payload
            r, _ = match.step()
            assert src['step'] == r['step'] and src['before_sha256'] == r['before_sha256']
            assert src['actions'] == r['actions'] and src['masks'] == r['masks']
            assert src['native_submissions'] == r['native_submissions'] and src['option_end'] == r['option_end']
            assert src['terminated'] == r['terminated'] and src['owner'] == r['owner'] and src['target'] == r['target']
            r['route'] = route_decision(before, match.payload, r)
            rows.append(r)
        assert match.done and match.info['battle_won'] == result['episode']['info']['battle_won']
        trajectory = out/'trajectory.jsonl.gz'
        with gzip.open(trajectory, 'wt') as f:
            for r in rows:
                f.write(json.dumps(r, separators=(',', ':'))+'\n')
        (out/'verified.json').write_text(json.dumps(dict(previous_result=rec['result_sha256'],
            previous_trajectory=result['trajectory_sha256'],observed_trajectory=digest(trajectory),steps=len(rows),
            previous_split='development',policy_sha256=digest(ckpt),route_sha256=digest(HERE/'route_metric.py'))) + '\n')
    finally:
        match.close()


def dispatch(i):
    out = HERE/'reference_development'/f'scene-{i:03d}'
    out.mkdir(parents=True,exist_ok=True)
    with (out/'native.log').open('w') as f:
        subprocess.run([str(PYTHON),str(Path(__file__).resolve()),str(i)],cwd=ROOT,
                       env=dict(os.environ,OPENBLAS_NUM_THREADS='1',OMP_NUM_THREADS='1'),
                       stdout=f,stderr=subprocess.STDOUT,check=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('scene',type=int,nargs='?')
    args = parser.parse_args()
    if args.scene:
        play(args.scene)
    else:
        with concurrent.futures.ThreadPoolExecutor(4) as pool:
            list(pool.map(dispatch,range(1,9)))
