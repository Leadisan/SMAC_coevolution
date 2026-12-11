"""Play and verify prospectively fixed policies in the same complete native SC2 games."""
from concurrent.futures import ThreadPoolExecutor
import gzip
import hashlib
import importlib.util
import json
import os
from pathlib import Path
import subprocess
import sys

from prepare import BASELINES, BASE, CONTRACT, HERE, LEARN, NATIVE, PHASE, PREVIOUS, ROOT, SEEDS, STUDY, arms, checkpoint, now, read, sha, write


def previous_helpers():
    original = sys.path.copy()
    try:
        spec = importlib.util.spec_from_file_location('previous_eval', PREVIOUS / 'evaluation/evaluate.py')
        module = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(module)
        return module
    finally:
        sys.path[:] = original


def freeze_sources():
    sources = read(PREVIOUS / 'evaluation/execution_freeze.json')
    assert all(sha(ROOT / k) == v for k, v in sources.items())
    paths = [HERE / f for f in ('evaluate.py', 'prepare.py', 'audit.py', 'protocol.json')]
    paths += [PREVIOUS / 'evaluation/evaluate.py', LEARN / 'route_runtime.py']
    runtime_extra = list(LEARN.glob('*features*.py')) + list(LEARN.glob('*geometry*.py'))
    for p in paths + runtime_extra:
        sources[str(p.relative_to(ROOT))] = sha(p)
    write(HERE / 'sources.json', sources)


def freeze_models():
    protocol = read(HERE / 'protocol.json')
    for s in SEEDS:
        assert read(LEARN / f'manifest-{s}.json')['sha256'] == protocol['nonoverlap_train_manifest_sha256'][str(s)]
    write(HERE / 'final_models.json', {'utc': now(), 'policy_hashes': {a:sha(checkpoint(a)) for a in arms()},
        'contract_sha256':sha(STUDY / 'model/contract.json'), 'source_sha256':sha(HERE / 'sources.json')})


def authorize_fresh():
    required = ['final_models.json', 'selected_rule.json', 'sources.json', 'protocol.json']
    write(HERE / 'fresh_release.json', {'utc':now(), 'purpose':'Parent explicitly released this new confirmation after candidate and manual comparator freeze.', 'receipts':{name:sha(HERE / name) for name in required}})


def guards(split, selected):
    if split not in ('development','fresh') or not set(selected) <= set(arms()):
        raise ValueError('Invalid split/arm')
    for name, ref in read(HERE / 'sources.json').items():
        assert sha(ROOT / name) == ref, name
    assert sha(HERE / f'{split}_manifest.json') == read(HERE / 'protocol.json')['splits'][split]['sha256']
    if split == 'fresh':
        for name, ref in read(HERE / 'fresh_release.json')['receipts'].items():
            assert sha(HERE / name) == ref, name
    if any(a.split('_')[0] not in BASELINES for a in selected) or split == 'fresh':
        models = read(HERE / 'final_models.json')
        assert models['source_sha256'] == sha(HERE / 'sources.json') and models['contract_sha256'] == sha(STUDY / 'model/contract.json')
        for a in selected:
            assert sha(checkpoint(a)) == models['policy_hashes'][a]


def folder_for(split, arm, scene):
    return HERE / 'games' / split / arm / f'scene-{scene:03}'


def one(split, arm, scene, folder):
    guards(split, [arm])
    helpers = previous_helpers()
    sys.path.insert(0, str(LEARN))
    from route_runtime import RouteMatch, RoutePolicy
    manifest = read(HERE / f'{split}_manifest.json')
    scenario = manifest['episodes'][scene - 1]
    kind = arm.split('_')[0]
    makers = {'parent': RoutePolicy.parent, 'human': RoutePolicy.heuristic, 'strong': RoutePolicy.strong}
    policy = makers[kind]() if kind in makers else RoutePolicy.load(checkpoint(arm))
    match = RouteMatch(scenario, manifest['env_args'], folder, read(CONTRACT), policy, plan='injured', rng_seed=scenario['sc2_seed'])
    try:
        trace = folder / 'trajectory.jsonl.gz'
        with gzip.open(trace, 'xt') as stream:
            while not match.done:
                manager = helpers.memory_key(match.manager)
                before = match.payload
                row, _ = match.step()
                row['manager_sha256'] = manager
                row['ally_hp_after'] = [u['effective_health']/(u['max_health']+u['max_shield']) if u['alive'] else 0. for _, u in sorted(match.payload['state']['allies'].items())]
                if row['owner'] is not None:
                    unit = before['state']['allies'][f"u{row['owner']}"]
                    row['owner_tag'] = unit['tag']
                    row['owner_position'] = unit['position']
                stream.write(json.dumps(row, separators=(',',':'), allow_nan=False) + '\n')
        replay = folder / 'episode.SC2Replay'
        episode = match.finish(replay)
        archive = helpers.prior.verify_replay(replay, episode['steps'])
        assert episode['complete'] and episode['scenario_sha256'] == scenario['sha256'] and episode['sc2_seed'] == scenario['sc2_seed']
        write(folder / 'result.json', dict(arm=arm, split=split, scene=scene, episode=episode, archive=archive, trajectory_sha256=sha(trace), source_sha256=sha(HERE/'sources.json'), policy_sha256=sha(checkpoint(arm)), manifest_sha256=sha(HERE/f'{split}_manifest.json'), finished=now()))
    finally:
        match.close()


def dispatch(job):
    split, arm, scene = job
    loc = folder_for(*job)
    if (loc/'completed.json').exists():
        return
    loc.mkdir(exist_ok=True, parents=True)
    for retry in range(2):
        num = 1
        while (loc/f'attempt-{num}').exists():
            num += 1
        folder = loc/f'attempt-{num}'
        folder.mkdir()
        started = now()
        with (folder/'process.log').open('x') as out:
            proc = subprocess.run([str(NATIVE), str(Path(__file__).resolve()), 'one', split, arm, str(scene), str(folder)], stdout=out, stderr=subprocess.STDOUT, cwd=ROOT, env=dict(os.environ, SC2PATH=str(ROOT/'StarCraftII'), OPENBLAS_NUM_THREADS='1', OMP_NUM_THREADS='1', MKL_NUM_THREADS='1', PYTHONDONTWRITEBYTECODE='1'))
        write(folder/'exit.json', dict(code=proc.returncode, started=started, finished=now()))
        if proc.returncode == 0:
            write(loc/'completed.json', dict(attempt=num, result_sha256=sha(folder/'result.json')))
            return
        err = (folder/'process.log').read_text(errors='replace')[-2000:]
        if retry or not any(tag in err.lower() for tag in ('timed out', 'connectionreset', 'websocket', 'port already')):
            raise RuntimeError(f'{folder}: {err}')


def batch(split, group, workers, limit=None):
    selected = arms({'baseline':BASELINES, 'learned':('control','revised'), 'all':(*BASELINES, 'control','revised')}[group])
    guards(split, selected)
    n = read(HERE/'protocol.json')['splits'][split]['n']
    if limit:
        assert split=='development'
        n = min(int(limit), n)
    jobs = [(split, a, s) for s in range(1,n+1) for a in selected]
    with ThreadPoolExecutor(max_workers=int(workers)) as pool:
        for _ in pool.map(dispatch, jobs):
            pass
    print(split, len(jobs), 'games complete')


if __name__ == '__main__':
    op, *args = sys.argv[1:]
    if op == 'sources': freeze_sources()
    elif op == 'models': freeze_models()
    elif op == 'authorize-fresh': authorize_fresh()
    elif op == 'one': one(args[0],args[1],int(args[2]),Path(args[3]))
    elif op == 'batch': batch(*args)
    else: raise ValueError(op)
