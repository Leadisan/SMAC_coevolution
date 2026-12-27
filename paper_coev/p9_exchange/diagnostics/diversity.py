"""Post hoc analysis of archived P9 SMACv2 proposals. NumPy only, no SC2 or LLM.

Run from RSI-STAR with baselines/.venv-marl/bin/python -B
paper_coev/p9_exchange/diagnostics/diversity.py to verify bundled results.
Use --write for explicit regeneration in this directory.
"""
from pathlib import Path
from itertools import combinations
import argparse
import csv
import io
import json
import os
import sys

for name in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS"):
    os.environ[name] = "1"
import numpy as np

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path.insert(0, str(ROOT / 'p9/smac'))
import core
import features

PROGRAMS = ('init1', 'joint2', 'open2')
RANK_TOL = 1e-6
EPS = 1e-6
SOURCES = {}


def source(f):
    SOURCES[str(f.relative_to(ROOT))] = core.sha(f)
    return f


def read_states():
    batches = []
    for seed in core.SEEDS:
        with np.load(source(core.path(seed) / 'states.npz')) as z:
            assert z['o'].shape == (512, 5, 92)
            batches.append({k: z[k] for k in z.files})
    return {k: np.concatenate([arr[k] for arr in batches]) for k in batches[0]}


def signature(lib, states, tactics=None):
    """Orthonormal basis of legal-action contrasts, one common design per program."""
    columns, _, _, _ = features.signals(lib, **states, tactics=tactics or features.blank())
    if tactics is None:
        # Intrinsic program only. Drop the reserved direct-priority column.
        columns = columns[..., :-1]
    av = states['av'].astype(bool)
    span = (np.where(av[..., None], columns, -np.inf).max(2)
            - np.where(av[..., None], columns, np.inf).min(2))
    active = (span > EPS).any(-1)
    # The same additive offset on every legal action has no effect on logits.
    columns = columns.astype(np.float64)
    avg = (av[..., None] * columns).sum(2) / av.sum(2)[..., None]
    x = (columns - avg[:, :, None, :])[av]
    assert np.isfinite(x).all()
    u, singular, _ = np.linalg.svd(x, full_matrices=False)
    rank = int((singular > RANK_TOL * singular[0]).sum())
    assert rank > 0
    return active, np.ascontiguousarray(u[:, :rank])


def pair(a, b):
    # Frobenius inner product of the two orthogonal projectors, normalized by
    # geometric mean rank. Basis rotations, rescaling and sign flips are immaterial.
    p, q = a
    r, s = b
    ri, rj = q.shape[1], s.shape[1]
    inner = np.square(q.T @ s).sum()
    return dict(jaccard=float((p & r).sum() / (p | r).sum()),
                subspace=float(inner / np.sqrt(ri * rj)),
                B_supported_by_A=float((p & r).sum() / r.sum()),
                B_projected_on_A=float(inner / rj))


def summary(rows):
    return {k: {f: round(float(fn([r[k] for r in rows])), 8) for f, fn in (
        ('mean', np.mean), ('median', np.median), ('p90', lambda x: np.quantile(x, .9)))}
            for k in rows[0]}


def compare(pairs, kind, output):
    rows = []
    for label_a, label_b, x, y in pairs:
        metrics = pair(x, y)
        # Directional coverage has no natural order for cross-team pairs.
        if kind.startswith('across_'):
            metrics = {k: metrics[k] for k in ['jaccard', 'subspace']}
        rows.append(metrics)
        output.append(dict(kind=kind, A=label_a, B=label_b, **metrics))
    return dict(n=len(rows), **summary(rows))


def render(rows):
    stream = io.StringIO()
    fields = list(dict.fromkeys(k for row in rows for k in row))
    writer = csv.DictWriter(stream, fieldnames=fields, lineterminator='\n')
    writer.writeheader()
    for row in rows:
        writer.writerow({k: round(v, 8) if isinstance(v, float) else v for k, v in row.items()})
    return stream.getvalue()


def main(write=False):
    source(ROOT / 'p9/smac/features.py')
    source(ROOT / 'p9/smac/train.py')
    source(ROOT / 'p9/smac/core.py')
    z = read_states()
    legal = z['av'].sum(-1) > 1
    contexts = dict(eligible=legal, vanguard=legal & z['lead'], rear=legal & ~z['lead'],
                    multiple_targets=z['av'][:, :, 6:].sum(-1) >= 2,
                    no_attack=legal & (z['av'][:, :, 6:].sum(-1) == 0),
                    tick20plus=legal & (z['t'][:, None] >= 20))
    denom = {k: int(v.sum()) for k, v in contexts.items()}
    rows, comparisons = [], []
    signatures = {k: {} for k in PROGRAMS}
    signatures.update({k: {} for k in ('T_F_old', 'T_O_old')})
    for s in core.SEEDS:
        plans = {k: core.read(source(core.path(s) / 'plans' / f'{k}.json')) for k in PROGRAMS}
        assert plans['init1']['invent'] == core.read(core.path(s) / 'init1.json')['bank']
        for k in PROGRAMS:
            lib = plans[k]['invent']
            sig = signature(lib, z)
            active, basis = sig
            assert not np.any(active & ~legal)
            signatures[k][s] = sig
            row = dict(seed=s, program=k, names='|'.join(h['name'] for h in lib),
                       features=features.dim(lib), rank=basis.shape[1], active=int(active.sum()))
            row.update({c: float((mask & active).sum() / denom[c]) for c, mask in contexts.items()})
            rows.append(row)
        for src, k in (('F', 'joint2'), ('O', 'open2')):
            tac = {h: plans[k][h] for h in features.blank()}
            signatures[f'T_{src}_old'][s] = signature(plans['init1']['invent'], z, tac)
    out = dict(analysis="post hoc, fixed P9 PPO1 pooled training states only",
               joint_steps=len(z['av']), denominators=denom, rank_tolerance=RANK_TOL,
               action_span_threshold=EPS, coverage={}, pairs={})
    for k in PROGRAMS:
        group = [r for r in rows if r['program'] == k]
        out['coverage'][k] = summary([{c: r[c] for c in contexts} for r in group])
        key = 'across_' + k
        out['pairs'][key] = compare(((s, t, signatures[k][s], signatures[k][t])
                                     for s, t in combinations(core.SEEDS, 2)), key, comparisons)
    for a, b in [*combinations(PROGRAMS, 2),
                 *((x, y) for x in ('T_F_old', 'T_O_old') for y in ('joint2', 'open2'))]:
        key = f'{a}_to_{b}'
        out['pairs'][key] = compare(((s, s, signatures[a][s], signatures[b][s])
                                     for s in core.SEEDS), key, comparisons)
    payload = {'coverage.csv': render(rows), 'pairwise.csv': render(comparisons),
               'summary.json': json.dumps(out, indent=2, sort_keys=True) + '\n',
               'sources.json': json.dumps(SOURCES, indent=2, sort_keys=True) + '\n'}
    for name, data in payload.items():
        f = HERE / name
        if write:
            f.write_text(data)
        elif f.read_text() != data:
            raise ValueError(f'Archived source or derived diagnostic differs: {name}')
    print("Wrote" if write else "Verified", len(rows), "program groups and", len(comparisons), "pairs")
    for k, v in out['pairs'].items():
        print(k, {key: v[key]['mean'] for key in v if key != 'n'})


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--write', action='store_true')
    main(parser.parse_args().write)
