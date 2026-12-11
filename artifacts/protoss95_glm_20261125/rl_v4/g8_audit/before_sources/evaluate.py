"""Unshaped, whole-game evaluation for one model or all fixed latent skills.

No RND, discriminator or reward hook is imported. --dry-run starts no native
games. Paired statistics consume the emitted episode records, never bonuses.
"""
from copy import copy
import json
from pathlib import Path
import sys

if __package__ in (None, ''):
    sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from rl_v4.paths import output_path
from rl_v4.rollout import build_parser, collect


def main(args=None):
    parser = build_parser(__doc__, purpose='evaluation')
    parser.add_argument('--all-latents', action='store_true', help='Evaluate every fixed z on the same openings')
    config = parser.parse_args(args)
    if config.purpose != 'evaluation':
        parser.error('evaluate.py only emits evaluation-purpose records')
    if config.group_size != 1:
        parser.error('greedy evaluation uses group-size=1; --all-latents selects skills')
    if not config.all_latents:
        result = collect(config)
        print(json.dumps(result, sort_keys=True))
        return result
    from rl_v4.numpy_inference import NumpyLatentPolicy
    policy = NumpyLatentPolicy.load(config.weights)
    if policy.num_latents <= 0:
        parser.error('--all-latents requires num_latents > 0')
    output = output_path(config.output)
    if not config.dry_run:
        output.mkdir(parents=True, exist_ok=False)
    candidates, episodes = [], []
    for z in range(policy.num_latents):
        cfg = copy(config)
        cfg.latent_policy = 'fixed:' + str(z)
        cfg.latent_window = 0
        cfg.output = output / ('z' + str(z))
        result = collect(cfg)
        candidates.append(dict(latent_z=z, **result))
        episodes.extend(dict(candidate_id='z' + str(z), **row) for row in result.get('episodes', []))
    result = dict(race=config.race, dry_run=config.dry_run, all_latents=True,
                  candidates=candidates, episodes=episodes,
                  native_games=sum(x.get('native_games', 0) for x in candidates),
                  metric='unshaped full-game win rate')
    if not config.dry_run:
        (output / 'evaluation.json').write_text(json.dumps(result, indent=2) + '\n')
    print(json.dumps(result, sort_keys=True))
    return result


if __name__ == '__main__':
    main()
