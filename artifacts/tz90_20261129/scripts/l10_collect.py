"""Work order #L-10: parallel slice launcher for G-9's option_rollout (one process plays its positions in sequence).

  l10_collect.py --mode option_eval|window_bc_collect|option_train --library K0|K1 [--weights MODEL.npz]
                  --schedule S.json --manifest M.json --start A --count N [--group-size G] [--sample-seed S]
                  --training-seed T --output DIR [--workers 20]

DIR/w00..w19 is one option_rollout output directory per slice (the collector refuses an existing output directory and
cannot resume). After a wave every (position, member) must have episode.npz + result.json in exactly one slice
directory; the positions a failed process left unfinished (an SC2 start or transport failure makes the collector
raise) are relaunched into fresh directories r00.., up to four waves. DIR/summary.json then holds every position's
outcome, number of active option windows and the recorded provenance. Exit status 0 only when the block is complete.
Process control: trials/rlv3_orchestrator.py (own process group per child, PDEATHSIG, only this run's SC2 are ever
terminated).
"""
import argparse
import importlib.util
import json
import re
import sys
import time
from pathlib import Path

TZ = Path('/home/ubuntu/yunpan/RSI-STAR/artifacts/tz90_20261129')
RS = TZ.parents[1]
S = RS / 'artifacts/protoss95_glm_20261125'
WORKERS = 20
OUTCOMES = ('win', 'loss', 'draw', 'timeout')

spec = importlib.util.spec_from_file_location('rlv3_orchestrator', S / 'trials/rlv3_orchestrator.py')
orch = importlib.util.module_from_spec(spec)
spec.loader.exec_module(orch)


def child_env():
    env = orch.child_env()
    for key in ('TMPDIR', 'TMP', 'TEMP'):                  # the iron-rule temp root (the collector pins its own inside RSI-STAR)
        env[key] = str(RS / '.tmp_l10')
    return env


def episode_dir(folder, position, member):
    return folder / ('%05d_%03d' % (position, member))


def slices(first, total, workers):
    base, extra = divmod(total, workers)
    out, start = [], first
    for worker in range(workers):
        count = base + (1 if worker < extra else 0)
        if count:
            out.append(dict(first=start, count=count, name='w%02d' % worker))
            start += count
    return out


def fresh_name(root, base):
    name, k = base, 0
    while (root / name).exists() or (root / (name + '.log')).exists():
        name, k = '%s_%d' % (base, k), k + 1
    return name


def split_jobs(root, positions, workers):
    limit = max(1, -(-len(positions) // workers))
    jobs = []
    for first, count in orch.runs(positions):
        for start in range(first, first + count, limit):
            jobs.append(dict(first=start, count=min(limit, first + count - start), name=fresh_name(root, 'r%02d' % len(jobs))))
    return jobs


def move_aside(source, target):
    target.parent.mkdir(parents=True, exist_ok=True)
    source.rename(target)


def finished(race_dir, position, group):
    return all((episode_dir(race_dir, position, m) / 'result.json').is_file() and (episode_dir(race_dir, position, m) / 'episode.npz').is_file()
               for m in range(group))


def play(root, jobs, make_argv, group):
    """Run the jobs; positions a failed process left unfinished are relaunched over several fresh processes."""
    history, attempts = [], []
    with orch.Watchdog() as dog:
        for attempt in range(4):
            for k, job in enumerate(jobs):
                if attempt == 0 and k:
                    time.sleep(0.7)                                  # stagger the first wave: twenty SC2 launched at once fail more often
                dog.spawn(make_argv(root, job), root / (job['name'] + '.log'), child_env())
            history += jobs
            started = {job['name']: time.time() for job in jobs}
            dog.wait_all()
            for job in jobs:
                job['seconds'] = round(time.time() - started[job['name']], 1)
            left = sorted({p for job in history for p in range(job['first'], job['first'] + job['count'])
                           if not any(finished(root / done['name'], p, group) for done in history)})
            failed = [child for child in dog.children if child.returncode != 0]
            attempts.append(dict(wave=attempt, processes=len(jobs), failed_processes=len(failed), unfinished=len(left)))
            if not left:
                break
            if attempt == 3 or not failed:
                raise SystemExit('%d positions still unfinished under %s after %d waves (%d failed processes)' % (len(left), root, attempt + 1, len(failed)))
            for job in history:                                   # every member of an unfinished group is replayed as a whole
                for position in left:
                    for member in range(group):
                        shard = episode_dir(root / job['name'], position, member)
                        if shard.is_dir():
                            move_aside(shard, root.parent / '_quarantine' / root.name / job['name'] / shard.name)
            jobs = split_jobs(root, left, WORKERS)
            attempts[-1]['relaunched_as'] = len(jobs)
    return dog.swept, attempts


def verify(root, manifest, first, count, group):
    """Every (position, member) of the block exactly once, with the manifest's seed and a legal outcome."""
    found, stray = {}, []
    for path in sorted(root.glob('*/[0-9][0-9][0-9][0-9][0-9]_[0-9][0-9][0-9]/result.json')):
        digits = re.fullmatch(r'(\d{5})_(\d{3})', path.parent.name)
        key = (int(digits.group(1)), int(digits.group(2)))
        if key in found:
            raise SystemExit('position %d member %d played twice under %s' % (*key, root))
        if not (path.parent / 'episode.npz').is_file():
            raise SystemExit('episode without data: %s' % path.parent)
        found[key] = json.loads(path.read_text())
    for path in sorted(root.glob('*/[0-9][0-9][0-9][0-9][0-9]_[0-9][0-9][0-9]/episode.npz')):
        if not path.with_name('result.json').is_file():
            stray.append(path.parent)
    for folder in stray:
        move_aside(folder, root.parent / '_quarantine' / root.name / folder.parent.name / folder.name)
    wanted = {(p, m) for p in range(first, first + count) for m in range(group)}
    problems = ['position %d member %d: seed %s is not the manifest\'s %s' % (*key, rec.get('sc2_seed'), manifest['episodes'][key[0]]['sc2_seed'])
                for key, rec in sorted(found.items()) if key[0] < len(manifest['episodes']) and rec.get('sc2_seed') != manifest['episodes'][key[0]]['sc2_seed']]
    problems += ['position %d member %d: outcome %r' % (*key, rec.get('outcome')) for key, rec in sorted(found.items()) if rec.get('outcome') not in OUTCOMES]
    problems += ['missing position %d member %d' % key for key in sorted(wanted - set(found))]
    problems += ['outside the block: position %d member %d' % key for key in sorted(set(found) - wanted)]
    return found, problems, stray


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('--mode', required=True, choices=('option_eval', 'window_bc_collect', 'option_train'))
    parser.add_argument('--library', required=True, choices=('K0', 'K1'))
    parser.add_argument('--weights')
    parser.add_argument('--schedule', required=True)
    parser.add_argument('--manifest', required=True)
    parser.add_argument('--start', type=int, default=0)
    parser.add_argument('--count', type=int, required=True)
    parser.add_argument('--group-size', type=int, default=1)
    parser.add_argument('--sample-seed', type=int, default=17)
    parser.add_argument('--training-seed', type=int, required=True)
    parser.add_argument('--output', required=True)
    parser.add_argument('--workers', type=int, default=WORKERS)
    a = parser.parse_args()
    manifest = json.loads(Path(a.manifest).read_text())
    root = Path(a.output).resolve()
    started, played = time.time(), False
    if root.exists():
        done = {p for p in range(a.start, a.start + a.count) if any(finished(folder, p, a.group_size) for folder in root.iterdir() if folder.is_dir())}
        missing = [p for p in range(a.start, a.start + a.count) if p not in done]
    else:
        root.mkdir(parents=True)
        done, missing = set(), list(range(a.start, a.start + a.count))
    argv = [str(orch.NATIVE), '-m', 'rl_v4.option_rollout', '--mode', a.mode, '--library', a.library, '--schedule', a.schedule,
            '--group-size', str(a.group_size), '--sample-seed', str(a.sample_seed), '--training-seed', str(a.training_seed)]
    if a.weights:
        argv += ['--weights', a.weights]
    make_argv = lambda folder, job: argv + ['--manifest', a.manifest, '--start', str(job['first']), '--count', str(job['count']),   # noqa: E731
                                           '--output', str(folder / job['name'])]
    swept, attempts = [], []
    if missing:
        played = True
        jobs = split_jobs(root, missing, a.workers) if any(root.iterdir()) else slices(a.start, a.count, a.workers)
        print('%s %s %s: %d of %d positions already finished, %d to play with %d processes' % (a.mode, a.library, root.name, len(done), a.count, len(missing), len(jobs)), flush=True)
        swept, attempts = play(root, jobs, make_argv, a.group_size)
    found, problems, stray = verify(root, manifest, a.start, a.count, a.group_size)
    summary = dict(kind='option_rollout_block', mode=a.mode, library=a.library, weights=a.weights, schedule=a.schedule, manifest=a.manifest, schedule_sha256=None,
                   start=a.start, count=a.count, group_size=a.group_size, sample_seed=a.sample_seed, training_seed=a.training_seed,
                   games=len(found), wins=sum(r.get('outcome') == 'win' for r in found.values()), seconds=round(time.time() - started, 1), played=played,
                   quarantined=len(stray), swept_sc2=swept, waves=attempts, problems=problems,
                   active_windows=sum(r.get('active_windows') or 0 for r in found.values()),
                   games_with_window=sum(bool(r.get('active_windows')) for r in found.values()),
                   outcomes={'%05d_%03d' % key: rec.get('outcome') for key, rec in sorted(found.items())},
                   provenance={k: sorted({json.dumps(rec.get(k), sort_keys=True) for rec in found.values()}) for k in ('library', 'library_sha256', 'model_sha256', 'schedule_sha256', 'source_sha256', 'expert_sha256', 'manifest_sha256', 'training_seed', 'num_latents', 'initial_latent_z', 'sampling', 'collection_mode')})
    (root / 'summary.json').write_text(json.dumps(summary, indent=1) + '\n')
    print(json.dumps({k: summary[k] for k in ('mode', 'library', 'games', 'wins', 'active_windows', 'games_with_window', 'seconds', 'quarantined', 'swept_sc2', 'waves')}), flush=True)
    if problems or swept or len(found) != a.count * a.group_size:
        for line in problems[:10]:
            print('  PROBLEM ' + line, flush=True)
        raise SystemExit('collection incomplete under %s' % root)
    return 0


if __name__ == '__main__':
    sys.exit(main())
