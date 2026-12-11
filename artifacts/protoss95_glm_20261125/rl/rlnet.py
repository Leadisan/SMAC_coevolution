"""Tiny per-unit network for the residual combat policy: a forward pass in numpy (game side) and its
initialisation. The policy logits are added to the baseline deployment's own command through a fixed prior,
so before training the policy is the baseline."""
import numpy as np

from rlfeat import DIM, N_ACT, F_TEAM

H = 128


def initial(seed=0):
    rng = np.random.default_rng(seed)
    w = dict(W1=rng.normal(0, 1 / 80 ** .5, (DIM, H)).astype(np.float32), b1=np.zeros(H, np.float32),
             W2=rng.normal(0, 1 / H ** .5, (H, H)).astype(np.float32), b2=np.zeros(H, np.float32),
             W3=rng.normal(0, 1 / H ** .5, (H, N_ACT)).astype(np.float32), b3=np.zeros(N_ACT, np.float32),
             W4=rng.normal(0, 1 / H ** .5, (H, 1)).astype(np.float32), b4=np.zeros(1, np.float32))
    return {k: v for k, v in w.items()}


def forward(w, x):
    """x [n, DIM] float32 -> (logits [n, N_ACT], value [n]) for every row given."""
    h1 = np.tanh(x @ w['W1'] + w['b1'])
    h2 = np.tanh(h1 @ w['W2'] + w['b2'])
    logits = h2 @ w['W3'] + w['b3']
    value = np.tanh(h2 @ w['W4'] + w['b4'])[:, 0]
    return logits, value


def value_of(w, x, alive):
    """Central value from the mean second-layer activation over living units."""
    h1 = np.tanh(x @ w['W1'] + w['b1'])
    h2 = np.tanh(h1 @ w['W2'] + w['b2'])
    pooled = (h2 * alive[:, None]).sum(0) / max(1., alive.sum())
    return float(np.tanh(pooled @ w['W4'] + w['b4'])[0])
