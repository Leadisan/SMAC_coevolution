"""Work order #L-9: wrapper around rl_v4.bc_filtered (G-8) for the BC arms of phase B; runs the training and records a summary.

  l9_bc_train.py --name colossus2x_lw025 --race protoss --out rl_v4/runs/l9_bc_protoss/colossus2x_lw025/model.pt
                  --init rl_v3/runs/bc_s3_dagger1/model_best.pt --gdemo-root data_g_demo/nat --gdemo-root data_g_demo/hard
                  --loss-weight 0.25 --cell-weight-json rl_v4/runs/l9_bc_protoss/cells_colossus2x.json
                  --epochs 8 --lr 1e-4 --device cuda:0 [--cache-copy-from rl_v3/runs/gdemo_cache_s3 --cache-dir ...]
  l9_bc_train.py --name wins_only --race zerg --out rl_v4/runs/l9_bc_zerg/wins_only/model_best.pt
                  --init ../tz90_20261129/zerg_rl/runs/bc_s3_h128/model_best.pt --shards ../tz90_20261129/zerg_rl/runs/demo_4k
                  --wins-only --epochs 8 --lr 1e-4 --device cuda:0

rl_v4.bc_filtered is run unchanged (python -m rl_v4.bc_filtered ...) from the Protoss study directory with the Torch
interpreter; paths are given as the G-8 README gives them (relative to that directory). G-8 has no --cosine-lr switch
(the work order's command line names it): the learning rate is constant, which is recorded in the summary.
--cache-copy-from copies an existing G-demo feature cache (read-only source, copied into the rl_v4 run directory that
bc_filtered is allowed to write to) so that the features of the 8,000 G demonstrations need not be computed again.
Nothing under rl_v3/, rl_v4/ or zerg_rl/ is modified.
"""
import argparse
import json
import os
import shutil
import subprocess
import sys
import time
from pathlib import Path

TZ = Path('/home/ubuntu/yunpan/RSI-STAR/artifacts/tz90_20261129')
RS = TZ.parents[1]
S = RS / 'artifacts/protoss95_glm_20261125'
TZ90 = TZ


def copy_cache(source, target):
    """Copy <source>/gdemo/<schema>/... into <target>/gdemo/... (the layout bc_filtered's reader expects)."""
    source, target = Path(source), Path(target)
    if not (source / 'gdemo').is_dir():
        return 0
    copied = 0
    for path in source.glob('gdemo/*/*/*/*.npz'):
        destination = target / path.relative_to(source)
        if not destination.exists():
            destination.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(path, destination)
            copied += 1
    return copied


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('--name', required=True)
    parser.add_argument('--race', required=True, choices=('protoss', 'zerg'))
    parser.add_argument('--out', required=True, help='.pt path relative to the Protoss study directory (inside rl_v4/)')
    parser.add_argument('--init', help='hot-start checkpoint (K=0, same race), relative to the study directory')
    parser.add_argument('--gdemo-root', action='append', default=[])
    parser.add_argument('--shards', action='append', default=[])
    parser.add_argument('--wins-only', action='store_true')
    parser.add_argument('--loss-weight', type=float)
    parser.add_argument('--cell-weight-json')
    parser.add_argument('--epochs', type=int, required=True)
    parser.add_argument('--lr', type=float, required=True)
    parser.add_argument('--device', default='cuda:0')
    parser.add_argument('--cache-dir')
    parser.add_argument('--cache-copy-from')
    parser.add_argument('--seed', type=int, default=17)
    a = parser.parse_args()
    trainpy = os.environ['TRAINPY']
    out_abs = (S / a.out).resolve()
    if not out_abs.is_relative_to(S / 'rl_v4'):
        raise SystemExit('bc_filtered only accepts outputs inside rl_v4/: %s' % out_abs)
    seconds = None
    if out_abs.exists() or out_abs.with_suffix('.npz').exists():
        print('checkpoint already there, nothing is overwritten: %s' % out_abs)
    else:
        out_abs.parent.mkdir(parents=True, exist_ok=True)
        argv = [trainpy, '-m', 'rl_v4.bc_filtered', '--race', a.race, '--output', a.out, '--epochs', str(a.epochs),
                '--lr', str(a.lr), '--device', a.device, '--seed', str(a.seed)]
        for root in a.gdemo_root:
            argv += ['--gdemo-root', root]
        for shard in a.shards:
            argv += ['--shards', shard]
        if a.init:
            argv += ['--init-checkpoint', a.init]
        if a.wins_only:
            argv += ['--wins-only']
        if a.loss_weight is not None:
            argv += ['--loss-weight', str(a.loss_weight)]
        if a.cell_weight_json:
            argv += ['--cell-weight-json', a.cell_weight_json]
        if a.cache_dir:
            argv += ['--cache-dir', a.cache_dir]
        env = dict(os.environ, PYTHONDONTWRITEBYTECODE='1', OMP_NUM_THREADS='1', OPENBLAS_NUM_THREADS='1', MKL_NUM_THREADS='1')
        for key in list(env):
            if key.lower().endswith('_proxy'):
                del env[key]
        copied = 0
        if a.cache_copy_from and a.cache_dir:
            copied = copy_cache((S / a.cache_copy_from).resolve(), (S / a.cache_dir).resolve())
            print('feature cache: %d files copied from %s' % (copied, a.cache_copy_from), flush=True)
        log = TZ90 / 'logs' / 'l9_bc' / (a.name + '.log')
        log.parent.mkdir(parents=True, exist_ok=True)
        started = time.time()
        print('bc_filtered %s start: %s' % (a.name, ' '.join(argv)), flush=True)
        with log.open('ab') as handle:
            code = subprocess.call(argv, cwd=str(S), env=env, stdout=handle, stderr=subprocess.STDOUT)
        seconds = round(time.time() - started, 1)
        if code != 0:
            print('bc_filtered %s FAILED (exit %s); log: %s' % (a.name, code, log), flush=True)
            return 1
    report_path = out_abs.with_suffix('.bc_report.json')
    report = json.loads(report_path.read_text()) if report_path.is_file() else {}
    history = report.get('history', [])
    summary = dict(name=a.name, race=a.race, checkpoint=str(out_abs), weights=str(out_abs.with_suffix('.npz')),
                   method='rl_v4.bc_filtered (G-8)', options=report.get('options', {}),
                   sources=report.get('sources', {}).get('episodes'), train_before_filter=report.get('train_before_filter', {}).get('episodes'),
                   validation_episodes=report.get('validation', {}).get('episodes'), train_after_filter=report.get('train_after_filter'),
                   train_outcomes=report.get('train_outcomes'), validation_outcomes=report.get('validation_outcomes'),
                   cell_weights=report.get('cell_weights'), parent=report.get('parent_checkpoint_sha256'), best_epoch=report.get('best_epoch'),
                   epochs=[dict(epoch=row['epoch'], train_nll=row['train']['nll'], train_accuracy=row['train']['alive_action_accuracy'],
                                validation_nll=row['validation']['nll'], validation_accuracy=row['validation']['alive_action_accuracy'],
                                validation_joint=row['validation']['joint_action_accuracy'], validation_value_mse=row['validation']['value_mse']) for row in history],
                   elapsed_s=seconds, cosine_lr=False)
    (out_abs.parent / 'summary.json').write_text(json.dumps(summary, indent=1, ensure_ascii=False) + '\n')
    print(json.dumps(summary, ensure_ascii=False), flush=True)
    return 0


if __name__ == '__main__':
    sys.exit(main())
