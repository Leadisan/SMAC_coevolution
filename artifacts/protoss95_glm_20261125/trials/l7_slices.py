"""Parallel slices of one command line over manifest positions, under the orchestrator's watchdog.

  l7_slices.py run --root DIR --first A --count N --workers W --python PY --template CMD
                  [--manifest M.json] [--reference trials/games/SPLIT/k_kiteafter] [--episode-format FMT] [--dry-run]

An independent driver for work order #L-7, for rl_v3.rollout (Protoss) and zerg_rl.rollout (Zerg) alike. It changes
nothing under rl_v3/ or zerg_rl/ and reuses the watchdog of
trials/rlv3_orchestrator.py: every child runs in its own process group with the study directory as working
directory, a failed slice is retried on its unfinished positions in a fresh directory, and only SC2 processes in
this run's own process groups are ever terminated. FMT names an episode folder from its manifest position:
g%04d_m00 for rl_v3.rollout, %05d_0 for zerg_rl.rollout.
CMD is split like a shell would; {output}, {first}, {count} and {name} are filled per slice.

When the slices are done, every position of [A, A+N) must have exactly one g<position>_m00/result.json. With
--manifest, each episode's sc2_seed must equal the manifest's seed at that position. With --reference (frozen G's
records of the same split, whose game numbers are position + 1), the seed must equal G's too. A per-slice
summary.json in the format trials/stage_e_pair.py reads is then written next to the games. Exit status 0 only
when every position is there once and every seed agrees.
"""
import argparse
import importlib.util
import json
import re
import shlex
import sys
from pathlib import Path

STUDY = Path(__file__).resolve().parent.parent
spec = importlib.util.spec_from_file_location('rlv3_orchestrator', STUDY / 'trials/rlv3_orchestrator.py')
orch = importlib.util.module_from_spec(spec)
spec.loader.exec_module(orch)


def locate(path):
    """Relative paths are taken from the study directory; everything must stay under RSI-STAR."""
    path = Path(path)
    path = (path if path.is_absolute() else STUDY / path).resolve()
    if not path.is_relative_to(STUDY.parents[1]):
        raise SystemExit('path must stay inside RSI-STAR: %s' % path)
    return path


def slices(first, total, workers):
    """Contiguous slices of [first, first + total), as equal as possible."""
    base, extra = divmod(total, workers)
    out, start = [], first
    for worker in range(workers):
        count = base + (1 if worker < extra else 0)
        if count:
            out.append(dict(worker=worker, first=start, count=count, name='w%02d' % worker))
            start += count
    return out


def g_record(folder, number):
    """Frozen G's result for game `number` under trials/games/<split>/<arm>/."""
    for name in ('%03d' % number, '%04d' % number, str(number)):
        marker = folder / name / 'complete.json'
        if marker.is_file():
            attempt = json.loads(marker.read_text())['attempt']
            return json.loads((folder / name / str(attempt) / 'result.json').read_text())
    return None


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('command', choices=['run'])
    parser.add_argument('--root', required=True)
    parser.add_argument('--first', type=int, required=True)
    parser.add_argument('--count', type=int, required=True)
    parser.add_argument('--workers', type=int, required=True)
    parser.add_argument('--python', required=True)
    parser.add_argument('--template', required=True)
    parser.add_argument('--manifest')
    parser.add_argument('--reference', help='trials/games/<split>/k_kiteafter, to check the game-number alignment against frozen G')
    parser.add_argument('--episode-format', default='g%04d_m00')
    parser.add_argument('--dry-run', action='store_true')
    a = parser.parse_args()
    if a.workers < 1 or a.count < 1 or a.workers > a.count:
        raise SystemExit('need 1 <= workers <= count')
    root = locate(a.root)
    if root.exists():
        raise SystemExit('output already exists (nothing is overwritten): %s' % root)
    manifest_path = locate(a.manifest) if a.manifest else None
    manifest = json.loads(manifest_path.read_text()) if manifest_path else None
    if manifest and a.first + a.count > len(manifest['episodes']):
        raise SystemExit('positions %d..%d leave the manifest of %d episodes' % (a.first, a.first + a.count - 1, len(manifest['episodes'])))
    jobs = slices(a.first, a.count, a.workers)

    def argv(job):
        command = a.template.format(output=root / job['name'], first=job['first'], count=job['count'], name=job['name'])
        return [a.python, *shlex.split(command)]

    for job in jobs:
        print('slice %s: positions %d..%d' % (job['name'], job['first'], job['first'] + job['count'] - 1))
        print('   ' + ' '.join(str(x) for x in argv(job)))
    if a.dry_run:
        return 0
    reference = locate(a.reference) if a.reference else None
    root.mkdir(parents=True)
    history, swept = orch.run_positions(root, jobs, argv, lambda folder, position: (folder / (a.episode_format % position) / 'result.json').is_file(),
                                        orch.child_env())
    games, problems = {}, []
    for job in history:
        for path in sorted((root / job['name']).glob('*/result.json')):
            digits = re.match(r'^g?(\d+)', path.parent.name)
            if not digits:
                continue                                    # a file of the tool itself, not an episode folder
            record = json.loads(path.read_text())
            episode = record.get('episode', record)         # rl_v3 nests the episode fields; zerg_rl keeps them at the top
            position = int(digits.group(1))
            if position in games:
                problems.append('position %d played twice (%s and %s)' % (position, games[position]['folder'], job['name']))
            seed = episode['sc2_seed']
            games[position] = dict(position=position, outcome=episode['outcome'], steps=episode.get('steps'), sc2_seed=seed,
                                   folder=job['name'], actions_sha256=record.get('actions_sha256'))
            if manifest and seed != manifest['episodes'][position]['sc2_seed']:
                problems.append('position %d: seed %s is not the manifest\'s %s' % (position, seed, manifest['episodes'][position]['sc2_seed']))
            if reference:
                g = g_record(reference, position + 1)
                if g is None:
                    problems.append('game %d: no frozen G record' % (position + 1))
                elif g['episode']['sc2_seed'] != seed:
                    problems.append('game %d: seed %s is not frozen G\'s %s' % (position + 1, seed, g['episode']['sc2_seed']))
    missing = [p for p in range(a.first, a.first + a.count) if p not in games]
    if missing:
        problems.append('%d positions without a game (first: %s)' % (len(missing), missing[:10]))
    wins = sum(g['outcome'] == 'win' for g in games.values())
    for job in history:
        rows = [dict(position=g['position'], outcome=g['outcome'], steps=g['steps']) for g in sorted(games.values(), key=lambda g: g['position'])
                if g['folder'] == job['name']]
        (root / job['name'] / 'summary.json').write_text(json.dumps(dict(manifest=str(manifest_path) if manifest_path else None, games=rows), indent=1) + '\n')
    report = dict(root=str(root), manifest=str(manifest_path) if manifest_path else None, first=a.first, count=a.count, games=len(games), wins=wins,
                  swept_sc2=swept, jobs=[dict(name=j['name'], first=j['first'], count=j['count']) for j in history], problems=problems)
    (root / 'summary.json').write_text(json.dumps(report, indent=1) + '\n')
    print('slices complete: %d games, %d wins, SC2 swept %s, %d jobs run, %d problem(s)' % (len(games), wins, swept, len(history), len(problems)))
    for line in problems[:20]:
        print('  PROBLEM: %s' % line)
    return 0 if not problems and not swept else (2 if not problems else 1)


if __name__ == '__main__':
    sys.exit(main())
