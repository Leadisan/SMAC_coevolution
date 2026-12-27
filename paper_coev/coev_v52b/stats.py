"""Episode-paired diagnostics conditioned on trained weights."""
import math
import numpy as np


def holm(ps):
    out, last = {}, 0.
    for i, k in enumerate(sorted(ps, key=ps.get)):
        last = max(last, min(1., ps[k] * (len(ps) - i)))
        out[k] = last
    return out


def effect(x, original=False):
    # Resample complete rows. A multinomial over observed row differences
    # is the same bootstrap distribution. Reproduce the original RNG for I.
    x = np.asarray(x, dtype=np.int32)
    rng = np.random.default_rng(20261213)
    n = len(x)
    if original:
        sims = np.concatenate([x[rng.integers(0, n, (1000, n))].sum(axis=1) for _ in range(50)])
    else:
        vals, counts = np.unique(x, return_counts=True)
        sims = rng.multinomial(n, counts / n, size=50000) @ vals
    ci = np.percentile(sims * 100. / n, [2.5, 97.5])
    return dict(n=n, net=int(x.sum()), pp=round(float(x.mean()) * 100, 6),
                paired_ci95_pp=ci.round(6).tolist())


def compare(a, b):
    x = np.asarray(a, dtype=int) - np.asarray(b, dtype=int)
    u, v = int((x == 1).sum()), int((x == -1).sum())
    n = u + v
    p = min(1., 2 * sum(math.comb(n, i) for i in range(min(u, v) + 1)) / 2**n)
    return dict(**effect(x), saved=u, lost=v, p=p)
