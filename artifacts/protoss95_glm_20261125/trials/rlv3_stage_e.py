"""Stage E driver: runs the orchestrator's command lines in order and applies the circuit breakers.

  rlv3_stage_e.py dagger --mode M --weights W.npz
        Gate 2, step 1: 1,000 student games on ppo_train_nat positions 0..999 and 1,000 on ppo_train_hard positions 0..999.
  rlv3_stage_e.py ppo --mode M --init-pt INIT.pt --npz W.npz --init-wins W --start-hard P --start-nat Q [--generations 10]
        Gate 3: per generation 400 hard + 200 natural games with 20 processes, then one KL-PPO update anchored at
        INIT_PT. Even generations add the 300-game development tracking. Stops on the first circuit breaker:
          * two consecutive tracking evaluations more than 12 wins below the starting checkpoint's W wins;
          * approx_kl > 0.05, or entropy < 0.015, or a non-finite metric, or a failed sampling / training run.
        Positions never overlap: generation g uses hard P+400(g-1).. and natural Q+200(g-1)...

The driver only calls `trials/rlv3_orchestrator.py` (which owns the watchdog) and `trials/rlv3_clean_check.sh`,
which must report clean before and after every large sampling. Every step is appended to
trials/rlv3_stage_e_progress.log. Hyperparameters are fixed here on purpose; they are not read from anywhere else.
"""
import argparse
import json
import math
import subprocess
import sys
import time
from pathlib import Path

STUDY = Path(__file__).resolve().parent.parent
ORCH = STUDY / 'trials/rlv3_orchestrator.py'
CLEAN = STUDY / 'trials/rlv3_clean_check.sh'
CURVE = STUDY / 'trials/rlv3_ppo_curve_s3.jsonl'
PROGRESS = STUDY / 'trials/rlv3_stage_e_progress.log'
RUNS = 'rl_v3/runs/ppo_s3'
HARD, NAT = 'trials/manifests/ppo_train_hard.json', 'trials/manifests/ppo_train_nat.json'
PPO = ['--kl-coef', '0.02', '--lr', '5e-5', '--epochs', '2', '--batch-size', '8', '--entropy-coef', '0.005', '--device', 'cuda']
METRICS = ('value_loss', 'policy_loss', 'entropy', 'approx_kl', 'reference_kl', 'clip_fraction')


def log(message):
    line = time.strftime('%Y-%m-%d %H:%M:%S ') + message
    print(line, flush=True)
    with PROGRESS.open('a') as handle:
        handle.write(line + '\n')


def run(argv):
    log('$ ' + ' '.join(str(a) for a in argv[1:]))
    return subprocess.call([str(a) for a in argv], cwd=str(STUDY))


def clean():
    out = subprocess.run(['bash', str(CLEAN)], capture_output=True, text=True).stdout
    ok = 'clean: yes' in out
    log('clean check: ' + ('yes' if ok else 'NO\n' + out))
    return ok


def orch(*args):
    return run([sys.executable, ORCH, *args])


def worker_dirs(root):
    return [str(p.relative_to(STUDY)) for p in sorted(p for p in (STUDY / root).glob('w*') if p.is_dir())]


def sample(weights, root, manifest, first, count, seed, mode):
    """True when complete and verified: status 0, or 2 = complete but a stray SC2 process had to be terminated."""
    return orch('sample', '--weights', weights, '--output', root, '--manifest', manifest, '--first', first, '--count', count,
                '--workers', '20', '--group-size', '1', '--sample-seed', seed, '--mode', mode) in (0, 2)


def sampled(root):
    """Both sampling parts of a generation finished and were verified."""
    done = True
    for part in ('hard', 'nat'):
        path = STUDY / root / part / 'orchestration.json'
        done = done and path.is_file() and json.loads(path.read_text()).get('status') == 'complete'
    return done


def dagger(a):
    if not clean():
        return 1
    ok = sample(a.weights, 'rl_v3/runs/dagger_s3/nat', NAT, 0, 1000, 1000, a.mode)
    ok = sample(a.weights, 'rl_v3/runs/dagger_s3/hard', HARD, 0, 1000, 1000, a.mode) and ok
    clean()
    log('DAgger sampling %s' % ('complete' if ok else 'FAILED'))
    return 0 if ok else 1


def ppo(a):
    # The first generation of this run was sampled by --start-pt (the anchor itself when the run starts at
    # generation 1); every later one by the checkpoint trained in the generation before.
    previous_pt, previous_npz, low = a.start_pt or a.init_pt, a.npz, 0
    for g in range(a.start_generation, a.start_generation + a.generations):
        root = '%s/g%02d' % (RUNS, g)
        if a.reuse_sampling and sampled(root):
            log('generation %d: sampling already complete and verified, reused' % g)
        else:
            if not clean():
                break
            seed = 1000 + g
            ok = sample(previous_npz, root + '/hard', HARD, a.start_hard + 400 * (g - 1), 400, seed, a.mode)
            ok = sample(previous_npz, root + '/nat', NAT, a.start_nat + 200 * (g - 1), 200, seed, a.mode) and ok
            if not clean():
                break
            if not ok:
                log('CIRCUIT BREAKER: sampling failed in generation %d' % g)
                break
        shards = worker_dirs(root + '/hard') + worker_dirs(root + '/nat')
        tracking = (['--dev-count', '300', '--dev-workers', '15', '--dev-mode', a.mode, '--dev-output', root + '/dev_eval']
                    if g % 2 == 0 else ['--dev-count', '0'])
        code = orch('train', '--generation', g, '--checkpoint', previous_pt, '--collections', *shards, '--output', root + '/model.pt',
                    '--ref-checkpoint', a.init_pt, *PPO, '--gpu', a.gpu, '--curve', CURVE, *tracking)
        if code != 0:
            log('CIRCUIT BREAKER: training failed in generation %d' % g)
            break
        line = json.loads(CURVE.read_text().splitlines()[-1])
        if line.get('generation') != g:
            log('CIRCUIT BREAKER: the curve file has no line for generation %d' % g)
            break
        train, dev = line['train'], line['dev']
        reasons = []
        if not all(math.isfinite(float(train[k])) for k in METRICS):
            reasons.append('a non-finite training metric')
        if train['approx_kl'] > 0.05:
            reasons.append('approx_kl %.4f > 0.05' % train['approx_kl'])
        if train['entropy'] < 0.015:
            reasons.append('entropy %.4f < 0.015' % train['entropy'])
        tracked = ''
        if dev:
            low = low + 1 if dev['overall']['wins'] < a.init_wins - 12 else 0
            tracked = ' | tracking wins %d/300 (natural %d/%d, hard %d/%d)' % (
                dev['overall']['wins'], dev['natural']['wins'], dev['natural']['games'], dev['hard']['wins'], dev['hard']['games'])
            if low >= 2:
                reasons.append('two consecutive tracking evaluations more than 12 wins below the starting %d' % a.init_wins)
        log('generation %d: sampling %d/%d (%.1f%%) | value_loss %.4f entropy %.4f approx_kl %.4f reference_kl %.4f clip %.4f%s' % (
            g, line['sampling']['wins'], line['episodes'], 100 * line['sampling']['win_rate'], train['value_loss'], train['entropy'],
            train['approx_kl'], train['reference_kl'], train['clip_fraction'], tracked))
        if reasons:
            log('CIRCUIT BREAKER at generation %d: %s' % (g, '; '.join(reasons)))
            break
        previous_pt, previous_npz = root + '/model.pt', root + '/model.npz'
    clean()
    return 0


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    commands = parser.add_subparsers(dest='command', required=True)
    d = commands.add_parser('dagger')
    d.add_argument('--mode', required=True)
    d.add_argument('--weights', required=True)
    p = commands.add_parser('ppo')
    p.add_argument('--mode', required=True)
    p.add_argument('--init-pt', required=True)
    p.add_argument('--npz', required=True)
    p.add_argument('--init-wins', type=int, required=True)
    p.add_argument('--start-hard', type=int, required=True)
    p.add_argument('--start-nat', type=int, required=True)
    p.add_argument('--generations', type=int, default=10)
    p.add_argument('--start-generation', type=int, default=1, help='resume here: --npz and --start-pt are then the checkpoint that sampled this generation')
    p.add_argument('--start-pt', help='the .pt whose exported --npz sampled the first generation of this run (default: the anchor)')
    p.add_argument('--reuse-sampling', action='store_true', help='do not sample again a generation whose two parts are complete and verified')
    p.add_argument('--gpu', type=int, default=0)
    a = parser.parse_args()
    log('=== %s starts: %s' % (a.command, vars(a)))
    return dagger(a) if a.command == 'dagger' else ppo(a)


if __name__ == '__main__':
    sys.exit(main())
