"""Run scripted arms: like the frozen runner, but tells the policy which game it is playing.

Usage: branchrun.py <splits> <arm> <workers> <first> <last>
Writes script.json next to each game with the script hash and the commands actually replaced.
"""
import gzip
import importlib.util
import json
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.dont_write_bytecode = True
sys.path.insert(0, str(HERE))
import run  # noqa: E402

n = run.n
ROOT = HERE.parents[2]


def one(split, arm, scene, folder):
    lock = n.read(n.arm_path(arm))
    n.verify(lock['sources'])
    m = n.read(n.manifest(split))
    s = m['episodes'][scene - 1]
    sys.path.insert(0, str(ROOT / 'artifacts/route_return_v2_20261119/evaluation'))
    from evaluate import previous_helpers
    prior = previous_helpers().prior
    sys.path.insert(0, str(n.BASE / 'runtime'))
    from timing_runtime import CONTRACT, TimingMatch, make_policy
    from team_match import TeamMatch
    spec = importlib.util.spec_from_file_location('in_game_tactic', ROOT / lock['module'])
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    match = TeamMatch(s, m['env_args'], folder, n.read(CONTRACT), make_policy('K1'), plan='injured', rng_seed=s['sc2_seed'])
    match.team = module.TeamPolicy(lock['variant'])
    match.team.bind(split, scene)
    try:
        trace = folder / 'trace.jsonl.gz'
        with gzip.open(trace, 'xt') as f:
            while not match.done:
                obs = match.payload['state']
                row, _ = match.step()
                a = row['actions']
                masks = row['masks']
                assert len(a) == 5 and all(mask[x] for mask, x in zip(masks, a))
                assert row['observation_errors'] == 0, (s, match.steps, row['observation_errors'])

                def unit(u):
                    return [u.get(k) for k in ('unit_type_id', 'position', 'health', 'shield', 'weapon_cooldown_loops')]
                allies = {k: unit(u) for k, u in obs['allies'].items() if u['alive']}
                foes = {k: unit(u) for k, u in obs['visible_enemies'].items()}
                slim = {'step': match.steps, 'allies': allies, 'visible_enemies': foes, 'masks': masks, 'actions': a,
                        'p0': row.get('p0', a), 'before': row['before_sha256'], 'skill': row['base_skill'],
                        'owner': row['owner'], 'target': row['target'], 'changed': a != row.get('p0', a),
                        'native': row['native_submissions'], 'done': match.done}
                if getattr(match, 'team', None) is not None and hasattr(match.team, 'telemetry'):
                    slim['tactic'] = match.team.telemetry
                f.write(json.dumps(slim, separators=(',', ':')) + '\n')
        replay = folder / 'episode.SC2Replay'
        ep = match.finish(replay)
        archive = prior.verify_replay(replay, ep['steps'])
        assert ep['complete'] and ep['scenario_sha256'] == s['sha256'] and ep['sc2_seed'] == s['sc2_seed']
        assert ep['balance_audit']['passed'] and archive['replay_sha256'] == n.sha(replay)
        n.write(folder / 'result.json', dict(split=split, arm=arm, scene=scene, episode=ep, archive=archive,
                                             arm_sha=n.sha(n.arm_path(arm)), manifest_sha=n.sha(n.manifest(split)),
                                             trace_sha=n.sha(trace)))
        n.write(folder / 'script.json', dict(split=split, scene=scene, script_sha=getattr(match.team, 'sha', None),
                                             key=getattr(match.team, 'key', None),
                                             applied=getattr(match.team, 'applied', None)))
    finally:
        match.close()


if __name__ == '__main__':
    n.one = one
    run.play(sys.argv[1].split(','), sys.argv[2].split(','), int(sys.argv[3]), int(sys.argv[4]), int(sys.argv[5]),
             sys.argv[6] if len(sys.argv) > 6 else None)
