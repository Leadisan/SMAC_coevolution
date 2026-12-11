"""Re-run archived development JOINT ACTIONS in native SC2, validating every state."""
import argparse
import concurrent.futures
import gzip
import hashlib
import json
import os
import random
import subprocess
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
EVAL = ROOT/'artifacts/skill_training_20261118/eval'
SOURCE = EVAL/'games/development'
INTERPRETER = ROOT/'SMAC_skills/sc2_skill_adapter/.venv/bin/python'
ADAPTER = ROOT/'SMAC_skills/sc2_skill_adapter'
os.environ['SC2PATH'] = str(ROOT/'StarCraftII')
sys.path.insert(0, str(ADAPTER))


def read(p):
    return json.loads(p.read_text())


def sha(p):
    return hashlib.sha256(p.read_bytes()).hexdigest()


def state_hash(payload):
    keys = ('allies', 'visible_enemies', 'relations', 'previous_action_ids', 'game_loop')
    encoded = json.dumps({k: payload['state'][k] for k in keys}, sort_keys=True, separators=(',', ':'))
    return hashlib.sha256(encoded.encode()).hexdigest()


def snapshot(payload):
    allies = payload['state']['allies']
    return [dict(tag=u['tag'], alive=u['alive'], cd=u['weapon_cooldown_loops'], pos=u['position'])
            for u in (allies[f'u{i}'] for i in range(5))]


def play(arm, scene, out):
    import numpy as np
    from absl import flags
    from bridge.config import public_brief
    from bridge.environment import ReplayableEnv, audit_unit_balance
    from bridge.feedback import action_feedback
    from bridge.policy import build_request
    from bridge.runner import initial_state_digest, outcome
    from bridge.scenarios import validate_manifest
    if not flags.FLAGS.is_parsed():
        flags.FLAGS(['development-playback'])
    game = SOURCE/arm/scene
    success = read(game/'completed.json')
    orig = game/f"attempt-{success['attempt']}"
    result = read(orig/'result.json')
    assert sha(orig/'result.json') == success['result_sha256']
    assert sha(orig/'trajectory.jsonl.gz') == result['trajectory_sha256']
    assert sha(orig/'episode.SC2Replay') == result['archive']['replay_sha256']
    assert read(orig/'exit.json')['returncode'] == 0 and result['episode']['complete']
    manifest_path = EVAL/'development_manifest.json'
    record = read(manifest_path)
    validate_manifest(record)
    scenario = record['episodes'][int(scene.split('-')[1])-1]
    assert result['scenario_sha256'] == scenario['sha256'] and result['split'] == 'development'
    assert (game.parent.name, int(scene.split('-')[1])) == (result['arm'], result['scene'])
    with gzip.open(orig/'trajectory.jsonl.gz', 'rt') as f:
        rows = [json.loads(line) for line in f]
    env = ReplayableEnv(dict(record['env_args'], seed=scenario['sc2_seed'], replay_dir=str(out)))
    try:
        random.seed(scenario['sc2_seed'])
        np.random.seed(scenario['sc2_seed'])
        env.reset_record(scenario)
        env.env.scenario_brief = public_brief(record['env_args'])
        data = env._controller.data()
        assert audit_unit_balance(env, data)['passed']
        initial = initial_state_digest(env)
        assert initial == result['initial_state_sha256']
        payload = build_request(env, data, 'stalker-option', scenario['index']+1)
        observed = []
        for i,r in enumerate(rows,1):
            assert i == r['step'] and state_hash(payload) == r['before_sha256'], (arm,scene,i,'state')
            masks = [list(map(int, env.get_avail_agent_actions(j))) for j in range(5)]
            assert masks == r['masks'] and all(m[a] for m,a in zip(masks, r['actions']))
            prior = snapshot(payload)
            actions = r['actions']
            loop = int(env._obs.observation.game_loop)
            assert loop == r['game_loop']
            hp = {u.tag:u.health for u in env.agents.values()}
            shields = {u.tag:u.shield for u in env.agents.values()}
            reward, terminated, info = env.step(actions)
            feedback = action_feedback(env,loop)
            assert feedback['response_mapping'] == r['native_response_mapping'] == 'exact'
            assert feedback['raw_response_results'] == r['native_response_codes']
            assert [feedback['actors'][f'u{j}']['submission'] for j in range(5)] == r['native_submissions']
            assert terminated == r['terminated'] == (i==len(rows))
            assert abs(reward-r['reward_env']) < 1e-8 and int(env._obs.observation.game_loop) == loop+8
            payload = build_request(env,data,'stalker-option',scenario['index']+1,hp,
                                    {f'u{j}':str(a) for j,a in enumerate(actions)},shields,feedback)
            after = snapshot(payload)
            if r['owner'] is not None:
                j = r['owner']
                assert prior[j]['cd']==r['owner_cd'] and after[j]['cd']==r['owner_cd_after']
                assert after[j]['alive']==r['owner_alive_after']
            observed.append({'step':i,'before_sha256':r['before_sha256'],'before':prior,'after':after})
        assert len(observed) == result['steps'] and outcome(info,env) == result['episode']['outcome']
        with gzip.open(out/'observations.jsonl.gz','xt') as f:
            for item in observed:
                f.write(json.dumps(item,separators=(',',':'))+'\n')
        (out/'verified.json').write_text(json.dumps(dict(arm=arm,scene=scene,steps=len(rows),
            scenario_sha256=scenario['sha256'],initial_sha256=initial,outcome=outcome(info,env),
            source_result_sha256=success['result_sha256'],source_trajectory_sha256=result['trajectory_sha256'],
            source_replay_sha256=result['archive']['replay_sha256'],observations_sha256=sha(out/'observations.jsonl.gz'),
            dev_manifest_sha256=sha(manifest_path),instrument_sha256=sha(Path(__file__))),indent=2)+'\n')
    finally:
        env.close()


def dispatch(game):
    arm,scene = game.parent.name, game.name
    where=HERE/'playback'/arm/scene
    for i in range(1,100):
        out=where/f'attempt-{i}'
        if (out/'verified.json').is_file() and (out/'exit.json').is_file() and read(out/'exit.json')['code']==0:
            return
        if not out.exists():
            break
    out.mkdir(parents=True)
    with (out/'process.log').open('x') as log:
        ret=subprocess.run([str(INTERPRETER),str(Path(__file__).resolve()),'--one',arm,scene,str(out)],
            env=dict(os.environ,OPENBLAS_NUM_THREADS='1',OMP_NUM_THREADS='1',MKL_NUM_THREADS='1'),stdout=log,stderr=subprocess.STDOUT)
    (out/'exit.json').write_text(json.dumps({'code':ret.returncode})+'\n')
    if ret.returncode:
        raise RuntimeError(str(out))


if __name__=='__main__':
    cli=argparse.ArgumentParser()
    cli.add_argument('--one',nargs=3)
    cli.add_argument('--workers',type=int,default=10)
    cli.add_argument('--arm')
    cli.add_argument('--scene')
    args=cli.parse_args()
    if args.one:
        play(args.one[0],args.one[1],Path(args.one[2]))
    else:
        jobs=[g for g in sorted(SOURCE.glob('*/*')) if g.is_dir() and
              (not args.arm or g.parent.name==args.arm) and (not args.scene or g.name==args.scene)]
        with concurrent.futures.ThreadPoolExecutor(args.workers) as ex:
            list(ex.map(dispatch,jobs))
