"""Work order #L-9: greedy evaluation of one frozen policy on a manifest slice, 20 SC2 processes, resumable.

  l9_eval.py --race zerg    --weights MODEL.npz --manifest z_dev.json --start 0 --count 300 --out DIR [--latent fixed:k]
  l9_eval.py --race protoss --weights MODEL.npz --manifest nat1.json  --start 0 --count 1000 --out DIR

Zerg goes through G-8's torch-free rl_v4.rollout (episode folders <position:05d>_<member:03d>), Protoss through the
frozen rl_v3.rollout with --mode combat_after_muster (episode folders g<position:04d>_m00). The slice is cut into 20
contiguous parts, one process each; a process that exits with an error (an SC2 start or connection failure) has its
unfinished positions relaunched over several fresh processes. With --out already there (an interrupted step) every
finished episode is kept and only the rest is played. Afterwards every position must be present exactly once with the
manifest's seed; DIR/summary.json holds the per-position outcomes. Process control: trials/rlv3_orchestrator.py (own
process group per child, PDEATHSIG, only this run's own SC2 processes are ever terminated).
"""
import argparse
import importlib.util
import json
import re
import shlex
import sys
import time
from pathlib import Path

TZ = Path('/home/ubuntu/yunpan/RSI-STAR/artifacts/tz90_20261129')
RS = TZ.parents[1]
S = RS / 'artifacts/protoss95_glm_20261125'
WORKERS = 20
OUTCOMES = ('win', 'loss', 'draw', 'tie', 'timeout')

spec = importlib.util.spec_from_file_location('rlv3_orchestrator', S / 'trials/rlv3_orchestrator.py')
orch = importlib.util.module_from_spec(spec)
spec.loader.exec_module(orch)


def child_env():
    env = orch.child_env()
    for key in ('TMPDIR', 'TMP', 'TEMP'):                  # the frozen collectors pin their own temp roots inside RSI-STAR
        env[key] = str(RS / '.tmp_l9')
    return env


def slices(first, total, workers):
    base, extra = divmod(total, workers)
    out, start = [], first
    for worker in range(workers):
        count = base + (1 if worker < extra else 0)
        if count:
            out.append(dict(worker=worker, first=start, count=count, name='w%02d' % worker))
            start += count
    return out


def episode_dir(race, folder, position, member):
    return folder / (('g%04d_m%02d' % (position, member)) if race == 'protoss' else ('%05d_%03d' % (position, member)))


def finished(race, folder, position):
    shard = episode_dir(race, folder, position, 0)
    return (shard / 'result.json').is_file() and (shard / 'episode.npz').is_file()


def fresh_name(root, base):
    name, k = base, 1
    while (root / name).exists() or (root / (name + '.log')).exists():
        name, k = '%s_%d' % (base, k), k + 1
    return name


def split_jobs(root, positions):
    limit = max(1, -(-len(positions) // WORKERS))
    jobs = []
    for first, count in orch.runs(positions):
        for start in range(first, first + count, limit):
            jobs.append(dict(first=start, count=min(limit, first + count - start), name=fresh_name(root, 'r%02d' % len(jobs))))
    return jobs


def move_aside(source, target):
    target.parent.mkdir(parents=True, exist_ok=True)
    source.rename(target)


def play(race, root, jobs, make_argv):
    history = []
    with orch.Watchdog() as dog:
        for attempt in range(4):
            for job in jobs:
                dog.spawn(make_argv(root, job), root / (job['name'] + '.log'), child_env())
            history += jobs
            dog.wait_all()
            left = sorted({p for job in history for p in range(job['first'], job['first'] + job['count'])
                           if not any(finished(race, root / done['name'], p) for done in history)})
            if not left:
                break
            failed = [child for child in dog.children if child.returncode != 0]
            if attempt == 3 or not failed:
                raise SystemExit('%d positions still unfinished under %s after %d attempts (%d failed processes)' % (len(left), root, attempt + 1, len(failed)))
            for job in history:
                for position in left:
                    shard = episode_dir(race, root / job['name'], position, 0)
                    if shard.is_dir():
                        move_aside(shard, root.parent / '_quarantine' / root.name / job['name'] / shard.name)
            jobs = split_jobs(root, left)
            print('  %d process(es) exited with an error (SC2 start or connection), %d position(s) unfinished: relaunched as %d process(es)' % (
                len(failed), len(left), len(jobs)), flush=True)
    return dog.swept


def field(record, key):
    """Zerg records keep outcome / sc2_seed at the top, the frozen rl_v3.rollout keeps them under 'episode'."""
    return (record.get('episode', record) if isinstance(record.get('episode'), dict) else record).get(key)


def verify(race, root, manifest, first, count):
    found, stray = {}, []
    for path in sorted(root.rglob('result.json')):
        name = path.parent.name
        digits = re.fullmatch(r'g(\d{4})_m\d\d', name) if race == 'protoss' else re.fullmatch(r'(\d{5})_(\d+)', name)
        if not digits:
            continue
        position = int(digits.group(1))
        if position in found:
            raise SystemExit('position %d played twice under %s' % (position, root))
        if not (path.parent / 'episode.npz').is_file():
            raise SystemExit('episode without data: %s' % path.parent)
        found[position] = json.loads(path.read_text())
    for path in sorted(root.rglob('episode.npz')):
        if not path.with_name('result.json').is_file():
            stray.append(path.parent)
    for folder in stray:
        move_aside(folder, root.parent / '_quarantine' / root.name / folder.parent.name / folder.name)
    problems = ['position %d: seed %s is not the manifest\'s %s' % (p, field(rec, 'sc2_seed'), manifest['episodes'][p]['sc2_seed'])
                for p, rec in sorted(found.items()) if field(rec, 'sc2_seed') != manifest['episodes'][p]['sc2_seed']]
    problems += ['position %d: outcome %r' % (p, field(rec, 'outcome')) for p, rec in sorted(found.items()) if field(rec, 'outcome') not in OUTCOMES]
    problems += ['missing position %d' % p for p in sorted(set(range(first, first + count)) - set(found))]
    return found, problems, stray


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('--race', required=True, choices=('zerg', 'protoss'))
    parser.add_argument('--weights', required=True)
    parser.add_argument('--manifest', required=True)
    parser.add_argument('--start', type=int, default=0)
    parser.add_argument('--count', type=int, required=True)
    parser.add_argument('--out', required=True)
    parser.add_argument('--latent', default=None, help='fixed:k for a latent model (Zerg)')
    parser.add_argument('--sample-seed', type=int, default=172)
    a = parser.parse_args()
    manifest = json.loads(Path(a.manifest).read_text())
    root = Path(a.out).resolve()
    started, played = time.time(), False
    if root.exists():
        done = {p for p in range(a.start, a.start + a.count) if any(finished(a.race, folder, p) for folder in root.iterdir() if folder.is_dir())}
        missing = [p for p in range(a.start, a.start + a.count) if p not in done]
    else:
        root.mkdir(parents=True)
        done, missing = set(), list(range(a.start, a.start + a.count))
    if a.race == 'protoss':
        argv = [str(orch.NATIVE), '-m', 'rl_v3.rollout', '--mode', 'combat_after_muster', '--greedy', '--group-size', '1', '--sample-seed', str(a.sample_seed)]
    else:
        argv = [str(orch.NATIVE), '-m', 'rl_v4.rollout', '--race', 'zerg', '--group-size', '1', '--greedy', '--purpose', 'evaluation', '--sample-seed', str(a.sample_seed)]
        if a.latent:
            argv += ['--latent-policy', a.latent]
    make_argv = lambda folder, job: argv + ['--manifest', a.manifest, '--start', str(job['first']), '--count', str(job['count']),   # noqa: E731
                                           '--weights', a.weights, '--output', str(folder / job['name'])]
    if missing:
        played = True
        jobs = split_jobs(root, missing) if any(root.iterdir()) else slices(a.start, a.count, WORKERS)
        print('%s %s: %d of %d positions already finished, %d to play with %d processes' % (a.race, root.name, len(done), a.count, len(missing), len(jobs)), flush=True)
        swept = play(a.race, root, jobs, make_argv)
    else:
        swept = []
    found, problems, stray = verify(a.race, root, manifest, a.start, a.count)
    outcomes = {p: field(rec, 'outcome') for p, rec in found.items()}
    summary = dict(race=a.race, weights=a.weights, manifest=a.manifest, latent=a.latent, start=a.start, count=a.count,
                   games=len(found), wins=sum(v == 'win' for v in outcomes.values()), seconds=round(time.time() - started, 1),
                   quarantined=len(stray), problems=problems, swept_sc2=swept,
                   outcomes={str(p): v for p, v in sorted(outcomes.items())})
    (root / 'summary.json').write_text(json.dumps(summary, indent=1) + '\n')
    print(json.dumps({k: v for k, v in summary.items() if k != 'outcomes'}), flush=True)
    if problems or swept or len(found) != a.count:
        for line in problems[:10]:
            print('  PROBLEM ' + line, flush=True)
        raise SystemExit('evaluation incomplete under %s' % root)
    return 0


if __name__ == '__main__':
    sys.exit(main())
