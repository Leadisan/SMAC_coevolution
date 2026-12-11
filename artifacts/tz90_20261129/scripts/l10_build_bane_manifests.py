"""Work order #L-10, phase 0: the baneling-only training manifests (zero leakage, far denser option windows).

  l10_build_bane_manifests.py            writes tz90_20261129/manifests/z_bc_train_bane.json and z_ppo_train_bane.json
                                         plus rl_v4/runs/l10_bane_loop/manifests_provenance.json

Source manifests (training panels, free to read): z_train_8k.json (8,000 openings) and z_ppo_train_12k.json (12,000
openings). Kept per episode: sc2_seed, episode_config, sha256; the top-level version / seed / env_args are kept as they
are; `index` becomes contiguous 0..N-1; the top-level sha256 is recomputed with the rule the existing manifests follow
(sha256 of the canonical JSON of everything except that field), and each kept episode's own sha256 is re-derived from
its episode_config so a corrupted copy cannot slip through.

Leakage check without opening any validation or sealed panel: the seed intervals of z_val and z_formal_1..3 come from
the registry tz90_20261129/manifests/index.json, those of z_dev / z_dev2 from the development manifests themselves.
"""
import hashlib
import json
import sys
from pathlib import Path

TZ = Path('/home/ubuntu/yunpan/RSI-STAR/artifacts/tz90_20261129')
MANIFESTS = TZ / 'manifests'
OUT = Path('/home/ubuntu/yunpan/RSI-STAR/artifacts/protoss95_glm_20261125/rl_v4/runs/l10_bane_loop')
SOURCES = (('z_train_8k', 'z_bc_train_bane'), ('z_ppo_train_12k', 'z_ppo_train_bane'))
REGISTERED = ('z_val', 'z_formal_1', 'z_formal_2', 'z_formal_3')      # never opened: registered intervals only
DEV = ('z_dev', 'z_dev2')
canonical = lambda o: json.dumps(o, sort_keys=True, separators=(',', ':'))   # noqa: E731


def top_sha256(manifest):
    return hashlib.sha256(canonical({k: v for k, v in manifest.items() if k != 'sha256'}).encode()).hexdigest()


def episode_sha256(config):
    return hashlib.sha256(canonical(config).encode()).hexdigest()


def main():
    registry = json.loads((MANIFESTS / 'index.json').read_text())
    index_sha = hashlib.sha256((MANIFESTS / 'index.json').read_bytes()).hexdigest()
    forbidden = []                                                  # (name, kind, seeds or interval)
    for name in REGISTERED:
        forbidden.append((name, 'registered interval (registry file not the panel itself)', set(range(registry[name]['min_seed'], registry[name]['max_seed'] + 1))))
    for name in DEV:
        forbidden.append((name, 'development manifest', {ep['sc2_seed'] for ep in json.loads((MANIFESTS / (name + '.json')).read_text())['episodes']}))
    problems, built, provenance = [], {}, dict(registry_index_sha256=index_sha, manifests={})
    for source, target in SOURCES:
        path = MANIFESTS / (source + '.json')
        parent = json.loads(path.read_text())
        if top_sha256(parent) != parent['sha256']:
            problems.append('%s: top-level sha256 does not match its own content' % source)
        kept = [ep for ep in parent['episodes'] if 'baneling' in ep['episode_config']['team_gen']['ally_team']]
        episodes = []
        for new_index, ep in enumerate(kept):
            if episode_sha256(ep['episode_config']) != ep['sha256']:
                problems.append('%s: episode %d has a sha256 that does not match its episode_config' % (source, ep['index']))
            episodes.append(dict(index=new_index, sc2_seed=ep['sc2_seed'], episode_config=ep['episode_config'], sha256=ep['sha256']))
        manifest = dict(version=parent['version'], seed=parent['seed'], env_args=parent['env_args'], episodes=episodes)
        manifest['sha256'] = top_sha256(manifest)
        seeds = {ep['sc2_seed'] for ep in episodes}
        if len(seeds) != len(episodes):
            problems.append('%s: a seed appears twice' % target)
        overlaps = {name: len(seeds & interval) for name, _, interval in forbidden}
        problems += ['%s overlaps %s in %d seeds' % (target, name, n) for name, n in overlaps.items() if n]
        parent_seeds = {ep['sc2_seed'] for ep in parent['episodes']}
        if not seeds <= parent_seeds:
            problems.append('%s: contains a seed outside its source manifest' % target)
        (MANIFESTS / (target + '.json')).write_text(json.dumps(manifest, sort_keys=True, separators=(',', ':')) + '\n')
        back = json.loads((MANIFESTS / (target + '.json')).read_text())
        if back != manifest:
            problems.append('%s: the written file does not read back identically' % target)
        built[target] = seeds
        provenance['manifests'][target] = dict(
            source=str(path), source_sha256=hashlib.sha256(path.read_bytes()).hexdigest(), source_episodes=len(parent['episodes']),
            filter='"baneling" in episode_config.team_gen.ally_team', episodes=len(episodes), first_seed=min(seeds), last_seed=max(seeds),
            min_seed_gap=min(b - a for a, b in zip(sorted(seeds), sorted(seeds)[1:])) if len(seeds) > 1 else None,
            sha256=manifest['sha256'], file_sha256=hashlib.sha256((MANIFESTS / (target + '.json')).read_bytes()).hexdigest(),
            overlap_with={name: n for name, n in overlaps.items()}, baneling_in_ally_team_all=sum('baneling' in ep['episode_config']['team_gen']['ally_team'] for ep in episodes))
        print('%s: %d of %d openings kept (seeds %d..%d), sha256 %s, overlap with registered/dev panels: %s' % (
            target, len(episodes), len(parent['episodes']), min(seeds), max(seeds), manifest['sha256'][:16], {k: v for k, v in overlaps.items() if v} or 'none'))
    (a, b) = (built[t] for _, t in SOURCES)
    both = len(a & b)
    if both:
        problems.append('the two new manifests share %d seeds' % both)
    provenance['overlap_between_the_two'] = both
    provenance['problems'] = problems
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / 'manifests_provenance.json').write_text(json.dumps(provenance, indent=1) + '\n')
    print('overlap between the two new manifests: %d | registry intervals: %s' % (both, {n: [registry[n]['min_seed'], registry[n]['max_seed']] for n in REGISTERED}))
    for line in problems:
        print('  PROBLEM ' + line)
    return 0 if not problems else 1


if __name__ == '__main__':
    sys.exit(main())
