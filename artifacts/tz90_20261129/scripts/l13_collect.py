"""Work order #L-12: 20-slice launcher for rl_v4.rollout / rl_v4.evaluate (one process plays its slice in sequence).
  l12_collect.py --tool rollout|evaluate --mode M --manifest M.json --start A --count N [--group-size G] [--sample-seed S]
                  [--purpose P] [--greedy] [--require-ctde-state] [--weights W.npz] --output DIR
Reuses the wave / relaunch / verification machinery of L-10's l10_collect.py unchanged; writes DIR/summary.json."""
import argparse, json, sys, time
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent))
import l10_collect as b   # noqa: E402


def main():
    p = argparse.ArgumentParser()
    for key in ('tool', 'mode', 'manifest', 'start', 'count', 'output'):
        p.add_argument('--' + key, required=True)
    p.add_argument('--group-size', type=int, default=1); p.add_argument('--sample-seed', type=int, default=17); p.add_argument('--purpose', default='training')
    p.add_argument('--greedy', action='store_true'); p.add_argument('--require-ctde-state', action='store_true'); p.add_argument('--weights'); p.add_argument('--race', default='zerg')
    a = p.parse_args()
    a.start, a.count = int(a.start), int(a.count)
    manifest = json.loads(Path(a.manifest).read_text()); root = Path(a.output).resolve(); started = time.time()
    if root.exists():
        done = {q for q in range(a.start, a.start + a.count) if any(b.finished(d, q, a.group_size) for d in root.iterdir() if d.is_dir())}
    else:
        root.mkdir(parents=True); done = set()
    missing = [q for q in range(a.start, a.start + a.count) if q not in done]
    argv = [str(b.orch.NATIVE), '-m', 'rl_v4.' + a.tool, '--race', a.race, '--mode', a.mode, '--group-size', str(a.group_size), '--sample-seed', str(a.sample_seed), '--purpose', a.purpose]
    argv += (['--greedy'] if a.greedy else []) + (['--require-ctde-state'] if a.require_ctde_state else []) + (['--weights', a.weights] if a.weights else [])
    make = lambda folder, job: argv + ['--manifest', a.manifest, '--start', str(job['first']), '--count', str(job['count']), '--output', str(folder / job['name'])]   # noqa: E731
    swept, waves = [], []
    if missing:
        jobs = b.split_jobs(root, missing, b.WORKERS) if any(root.iterdir()) else b.slices(a.start, a.count, b.WORKERS)
        print('%s %s: %d to play with %d processes' % (a.tool, root.name, len(missing), len(jobs)), flush=True)
        swept, waves = b.play(root, jobs, make, a.group_size)
    found, problems, stray = b.verify(root, manifest, a.start, a.count, a.group_size)
    summary = dict(tool=a.tool, mode=a.mode, weights=a.weights, manifest=a.manifest, start=a.start, count=a.count, group_size=a.group_size, sample_seed=a.sample_seed,
                   purpose=a.purpose, games=len(found), wins=sum(r.get('outcome') == 'win' for r in found.values()), seconds=round(time.time() - started, 1),
                   quarantined=len(stray), swept_sc2=swept, waves=waves, problems=problems, has_native_rewards=sorted({str(r.get('has_native_rewards')) for r in found.values()}),
                   ctde_state_dim=sorted({str(r.get('ctde_state_dim')) for r in found.values()}), modes=sorted({str(r.get('mode')) for r in found.values()}),
                   outcomes={'%05d_%03d' % k: r.get('outcome') for k, r in sorted(found.items())}, seeds={str(k[0]): r.get('sc2_seed') for k, r in sorted(found.items())})
    (root / 'summary.json').write_text(json.dumps(summary, indent=1) + '\n')
    print(json.dumps({k: summary[k] for k in ('tool', 'mode', 'games', 'wins', 'seconds', 'quarantined', 'swept_sc2', 'has_native_rewards', 'ctde_state_dim', 'modes')}), flush=True)
    if problems or swept or len(found) != a.count * a.group_size:
        raise SystemExit('collection incomplete under %s: %s' % (root, problems[:5]))
    return 0


if __name__ == '__main__':
    sys.exit(main())
