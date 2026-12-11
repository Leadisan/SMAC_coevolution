"""Parity check of the modified rl_v3 (delivery G-6, landed 2026-11-30 14:34-14:54) against records made with the code
that ran Stage E. The earlier sources are gone, so the comparison is behavioural, on records of checkpoint g10:

  P1  greedy evaluation, 300 games on ppo_dev_eval       -> rl_v3/runs/ppo_s3/g10/dev_eval      (tracking of g10)
  P2  sampling, 20 games on ppo_train_hard 4600..4619    -> rl_v3/runs/ppo_s3/g10/hard/w00       (sampled by g09, seed 1010)
  P3  one more training pass g09 -> g10 on g10's shards   -> rl_v3/runs/ppo_s3/g10 (per-epoch metrics, model.pt)

  rlv3_g6_parity.py run      plays and trains P1, P2, P3 in that order (nothing else may use SC2 meanwhile)
  rlv3_g6_parity.py report   compares them with the earlier records, step by step where the records allow
"""
import gzip
import json
import subprocess
import sys
from pathlib import Path

STUDY = Path(__file__).resolve().parent.parent
ORCH = STUDY / 'trials/rlv3_orchestrator.py'
OUT = 'rl_v3/runs/parity_f'
G10, G09 = 'rl_v3/runs/ppo_s3/g10', 'rl_v3/runs/ppo_s3/g09'
CURVE_NEW = STUDY / 'trials/rlv3_ppo_curve_parity_f.jsonl'
CURVE_OLD = STUDY / 'trials/rlv3_ppo_curve_s3.jsonl'
MODE = 'combat_after_muster'


def orch(*args):
    code = subprocess.call([sys.executable, str(ORCH), *args], cwd=str(STUDY))
    print('-> exit %d' % code, flush=True)
    return code


def g10_line():
    rows = [json.loads(line) for line in CURVE_OLD.read_text().splitlines() if line.strip()]
    return [row for row in rows if row['generation'] == 10][-1]


def run(part):
    if part in ('P1', 'all'):
        orch('dev', '--weights', G10 + '/model.npz', '--output', OUT + '/g10_dev_eval', '--manifest', 'trials/manifests/ppo_dev_eval.json',
             '--first', '0', '--count', '300', '--workers', '15', '--mode', MODE)
    if part in ('P2', 'all'):
        orch('sample', '--weights', G09 + '/model.npz', '--output', OUT + '/g09_hard_w00', '--manifest', 'trials/manifests/ppo_train_hard.json',
             '--first', '4600', '--count', '20', '--workers', '20', '--group-size', '1', '--sample-seed', '1010', '--mode', MODE)
    if part in ('P3', 'all'):
        orch('train', '--generation', '10', '--checkpoint', G09 + '/model.pt', '--collections', *g10_line()['collections'],
             '--output', OUT + '/retrain_g10/model.pt', '--ref-checkpoint', 'rl_v3/runs/bc_s3_dagger1/model.pt',
             '--kl-coef', '0.02', '--lr', '5e-5', '--epochs', '2', '--batch-size', '8', '--entropy-coef', '0.005', '--device', 'cuda',
             '--gpu', '0', '--curve', CURVE_NEW, '--dev-count', '0')


def games(root):
    out = {}
    for path in sorted((STUDY / root).glob('w*/game[0-9][0-9][0-9][0-9]/result.json')):
        r = json.loads(path.read_text())
        out[r['episode']['position'] if 'position' in r['episode'] else int(path.parent.name[4:])] = (path.parent, r)
    return out


def traces_equal(first, second):
    """The gzip container carries a timestamp; the decompressed rows are what the policy saw and did."""
    def rows(path):
        with gzip.open(path / 'public_trace.jsonl.gz', 'rt') as handle:
            return [line.rstrip('\n') for line in handle]
    return rows(first) == rows(second)


def p1():
    old, new = games(G10 + '/dev_eval'), games(OUT + '/g10_dev_eval')
    common = sorted(set(old) & set(new))
    same = dict(actions=0, trace=0, outcome=0, steps=0)
    for i in common:
        a, b = old[i][1], new[i][1]
        same['actions'] += a['actions_sha256'] == b['actions_sha256']
        same['trace'] += traces_equal(old[i][0], new[i][0])
        same['outcome'] += a['episode']['outcome'] == b['episode']['outcome']
        same['steps'] += a['episode'].get('steps') == b['episode'].get('steps')
    wins = lambda g: sum(v[1]['episode']['outcome'] == 'win' for v in g.values())
    print('P1 greedy evaluation, g10 on ppo_dev_eval: old %d games (%d wins), new %d games (%d wins), %d positions in common' % (
        len(old), wins(old), len(new), wins(new), len(common)))
    print('   identical action sequences (actions_sha256): %d/%d | identical decompressed public traces: %d/%d | same outcome: %d/%d | same length: %d/%d' % (
        same['actions'], len(common), same['trace'], len(common), same['outcome'], len(common), same['steps'], len(common)))
    bad = [i for i in common if old[i][1]['actions_sha256'] != new[i][1]['actions_sha256']]
    print('   first positions whose actions differ: %s' % bad[:10])
    return len(common) == 300 and all(v == len(common) for v in same.values())


def shards(root):
    out = {}
    for path in sorted((STUDY / root).glob('w*/g[0-9][0-9][0-9][0-9]_m[0-9][0-9]/result.json')):
        out[path.parent.name] = (path.parent, json.loads(path.read_text()))
    return out


def p2():
    import numpy as np
    old, new = shards(G10 + '/hard'), shards(OUT + '/g09_hard_w00')
    old = {name: value for name, value in old.items() if name in new}      # positions 4600..4619 were w00's slice
    common = sorted(set(old) & set(new))
    same = dict(actions=0, outcome=0, integers=0, floats=0, logprob=0)
    for name in common:
        a, b = old[name][1], new[name][1]
        same['actions'] += a['actions_sha256'] == b['actions_sha256']
        same['outcome'] += a['episode']['outcome'] == b['episode']['outcome']
        x, y = [np.load(d / 'episode.npz') for d, _ in (old[name], new[name])]
        same_shape = sorted(x.files) == sorted(y.files) and all(x[k].shape == y[k].shape for k in x.files)
        if not same_shape:
            continue
        same['integers'] += all(bool((x[k] == y[k]).all()) for k in x.files if x[k].dtype.kind in 'biu')
        same['floats'] += all(bool(np.allclose(x[k], y[k], atol=1e-5, rtol=1e-4)) for k in x.files if x[k].dtype.kind == 'f')
        same['logprob'] += bool(np.allclose(x['old_log_prob'], y['old_log_prob'], atol=1e-5, rtol=1e-4))
    n = len(common)
    print('P2 sampling, g09 on ppo_train_hard 4600..4619 with seed 1010 (the shards that trained g10): old %d episodes, new %d episodes, %d in common' % (
        len(old), len(new), n))
    print('   identical action sequences (actions_sha256): %d/%d | identical sampling probabilities: %d/%d | same outcome: %d/%d' % (
        same['actions'], n, same['logprob'], n, same['outcome'], n))
    print('   every integer array of episode.npz identical (actions, masks, roles): %d/%d | every float array identical to 1e-5 (features, values): %d/%d' % (
        same['integers'], n, same['floats'], n))
    bad = [name for name in common if old[name][1]['actions_sha256'] != new[name][1]['actions_sha256']]
    print('   episodes whose actions differ: %s' % bad[:10])
    return n == 20 and all(v == n for v in same.values())


def p3():
    import torch
    if not CURVE_NEW.is_file():
        print('P3: no training run recorded')
        return False
    old, new = g10_line()['train'], json.loads(CURVE_NEW.read_text().splitlines()[-1])['train']
    ok = len(old['per_epoch']) == len(new['per_epoch'])
    print('P3 training g09 -> g10 on the same 600 episodes, seed 17: per-epoch metrics old -> new (relative difference)')
    for e, (x, y) in enumerate(zip(old['per_epoch'], new['per_epoch']), 1):
        counts = ('optimizer_batches', 'valid_steps', 'decisions')
        same_counts = all(x[k] == y[k] for k in counts)
        ok = ok and same_counts
        print('   epoch %d: counts %s (%s)' % (e, [x[k] for k in counts], 'same' if same_counts else 'DIFFERENT %s' % [y[k] for k in counts]))
        for k in ('value_loss', 'policy_loss', 'entropy', 'approx_kl', 'reference_kl', 'clip_fraction'):
            rel = abs(y[k] - x[k]) / max(1e-12, abs(x[k]))
            ok = ok and rel < 1e-3
            print('      %-14s %.10f -> %.10f  (%.2e)' % (k, x[k], y[k], rel))
    a = torch.load(STUDY / G10 / 'model.pt', map_location='cpu')
    b = torch.load(STUDY / OUT / 'retrain_g10/model.pt', map_location='cpu')
    worst, total, n = (0., ''), 0., 0
    same_layout = sorted(a['state_dict']) == sorted(b['state_dict'])
    for k in a['state_dict']:
        x, y = a['state_dict'][k], b['state_dict'][k]
        same_layout = same_layout and x.shape == y.shape
        if x.is_floating_point() and x.shape == y.shape:
            d = float((x - y).abs().max())
            total, n = total + d, n + 1
            worst = max(worst, (d, k))
    print('   network tensors compared: %d | same layout: %s | mean of per-tensor max|diff|: %.3e | largest max|diff|: %.3e (%s)' % (
        n, same_layout, total / max(1, n), worst[0], worst[1]))
    for k in ('config', 'numpy_sha256'):
        print('   %s old %s | new %s' % (k, json.dumps(a.get(k))[:120], json.dumps(b.get(k))[:120]))
    return ok and same_layout and n > 0 and worst[0] < 1e-4


def report():
    results = {}
    if (STUDY / OUT / 'g10_dev_eval/summary.json').is_file():
        results['P1'] = p1()
    if (STUDY / OUT / 'g09_hard_w00/orchestration.json').is_file():
        results['P2'] = p2()
    results['P3'] = p3()
    print('verdict: ' + ', '.join('%s %s' % (k, 'IDENTICAL' if v else 'DIFFERENT') for k, v in results.items()))
    return 0 if results and all(results.values()) else 1


if __name__ == '__main__':
    command = sys.argv[1] if len(sys.argv) > 1 else 'report'
    if command == 'run':
        for part in (sys.argv[2:] or ['P1', 'P2', 'P3']):
            run(part)
    else:
        sys.exit(report())
