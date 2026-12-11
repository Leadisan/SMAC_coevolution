"""Paired full-episode evaluation on an explicit immutable Zerg manifest slice."""
import argparse
import json
import signal
from rl_v3.paths import output_path
from .rollout import manifest_slice, run_episode, expert_fingerprint


def main(args=None):
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--manifest', required=True)
    p.add_argument('--start', type=int, default=0)
    p.add_argument('--count', type=int, default=1)
    p.add_argument('--expert', default='z_v2:base=hybrid_open,fm=on')
    p.add_argument('--weights', required=True)
    p.add_argument('--mode', choices=('full_team', 'hybrid'), default='full_team')
    p.add_argument('--hybrid-cfg')
    p.add_argument('--output', required=True)
    cfg = p.parse_args(args)
    manifest, positions = manifest_slice(cfg.manifest, cfg.start, cfg.count, 'evaluation')
    output = output_path(cfg.output)
    output.mkdir(parents=True, exist_ok=False)
    fingerprint = expert_fingerprint(cfg.expert)
    pairs = []
    for position in positions:
        expert = run_episode(manifest, position, output/f'{position:05d}_expert', cfg.expert,
                             purpose='evaluation', fingerprint=fingerprint)
        learner = run_episode(manifest, position, output/f'{position:05d}_learner', cfg.expert, cfg.weights,
                              cfg.mode, greedy=True, purpose='evaluation', hybrid_cfg=cfg.hybrid_cfg,
                              fingerprint=fingerprint)
        if expert['initial_state_sha256'] != learner['initial_state_sha256']:
            raise ValueError('paired native initial states differ')
        pairs.append(dict(position=position, expert=expert['outcome'], learner=learner['outcome']))
    report = dict(completed=len(pairs), expert_wins=sum(r['expert']=='win' for r in pairs),
                  learner_wins=sum(r['learner']=='win' for r in pairs), pairs=pairs)
    (output/'evaluation.json').write_text(json.dumps(report, indent=2))
    print(json.dumps(report))
    return report


if __name__ == '__main__':
    def stop(signum, frame):
        raise KeyboardInterrupt(f'signal {signum}')
    signal.signal(signal.SIGTERM, stop)
    main()
