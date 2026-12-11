"""Greedy evaluation of one exported checkpoint on a slice of a manifest. Development tracking only, never acceptance.

  rlv3_eval_manifest.py --weights MODEL.npz --manifest MANIFEST.json --output DIR --first A --count C [--mode full_team]

Plays manifest positions A..A+C-1 (zero-based) with the neural policy greedy, one game each, and writes
DIR/game%04d/{episode.npz, result.json} and DIR/summary.json. It calls rl_v3's own episode routine as a library,
exactly as rl_v3/evaluate.py does; the shards are tagged purpose='evaluation', so no trainer accepts them.
The frozen G numbers for the same openings come from the frozen runner (trials/ppo_manifests.py baseline).
"""
import argparse
import json
import sys
from pathlib import Path

STUDY = Path(__file__).resolve().parent.parent
sys.dont_write_bytecode = True
sys.path.insert(0, str(STUDY))
from rl_v3.baseline import sha256, verify_g  # noqa: E402
from rl_v3.numpy_inference import NumpyPolicy  # noqa: E402
from rl_v3.paths import output_path  # noqa: E402
from rl_v3.rollout import PairOption, native_runtime, run_episode  # noqa: E402


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--weights', type=Path, required=True)
    parser.add_argument('--manifest', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--first', type=int, default=0, help='zero-based manifest position of the first game')
    parser.add_argument('--count', type=int, required=True)
    parser.add_argument('--mode', default='full_team')
    args = parser.parse_args()
    if args.first < 0 or args.count < 1:
        parser.error('--first must be >= 0 and --count >= 1')
    output = output_path(args.output)
    output.mkdir(parents=True, exist_ok=False)
    proof = verify_g()
    _, _, _, _, validate = native_runtime(output)
    manifest = json.loads(args.manifest.read_text())
    validate(manifest)
    if args.first + args.count > len(manifest['episodes']):
        parser.error('slice beyond the manifest (%d episodes)' % len(manifest['episodes']))
    weights = args.weights.resolve()
    digest = sha256(weights)
    policy = NumpyPolicy.load(weights)
    games = []
    for j in range(args.first, args.first + args.count):
        scene = manifest['episodes'][j]
        game = run_episode(scene, manifest['env_args'], output / ('game%04d' % j), policy, digest, args.mode, 0, True,
                           PairOption(enabled=False), group_id=j, purpose='evaluation')
        if not game['episode']['complete'] or not game['native_process_closed']:
            raise RuntimeError('incomplete game or SC2 process left open at position %d' % j)
        games.append(dict(position=j, sc2_seed=scene['sc2_seed'], outcome=game['episode']['outcome'], steps=game['episode']['steps']))
        print('complete', j, game['episode']['outcome'], flush=True)
    summary = dict(purpose='evaluation', mode=args.mode, model_sha256=digest, weights=str(weights), manifest=str(args.manifest.resolve()),
                   manifest_sha256=manifest['sha256'], first=args.first, count=args.count, g=proof, completed=len(games),
                   wins=sum(g['outcome'] == 'win' for g in games), games=games)
    (output / 'summary.json').write_text(json.dumps(summary, indent=1) + '\n')
    print(json.dumps({k: v for k, v in summary.items() if k != 'games'}), flush=True)


if __name__ == '__main__':
    main()
