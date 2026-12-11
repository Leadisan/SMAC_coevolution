"""Per-unit network of the residual combat policy (second version): numpy forward pass and initialisation.
The central value pools over living units at one beat; the same formula is used for rollouts and in training."""
import numpy as np

import rlfeat2

N_ACT = rlfeat2.N_ACT


def initial(variant, seed=0):
    dim, h = rlfeat2.DIMS[variant], rlfeat2.HIDDENS[variant]
    rng = np.random.default_rng(seed)
    return dict(W1=rng.normal(0, dim ** -.5, (dim, h)).astype(np.float32), b1=np.zeros(h, np.float32),
                W2=rng.normal(0, h ** -.5, (h, h)).astype(np.float32), b2=np.zeros(h, np.float32),
                W3=rng.normal(0, h ** -.5, (h, N_ACT)).astype(np.float32), b3=np.zeros(N_ACT, np.float32),
                W4=rng.normal(0, h ** -.5, (h, 1)).astype(np.float32), b4=np.zeros(1, np.float32))


def forward(w, x):
    """x [n, dim] -> logits [n, N_ACT] and second-layer activations [n, H]."""
    h2 = np.tanh(np.tanh(x @ w['W1'] + w['b1']) @ w['W2'] + w['b2'])
    return h2 @ w['W3'] + w['b3'], h2


def value_of(w, h2, alive):
    """Value of one beat: mean second-layer activation over living units only."""
    weight = alive.astype(np.float64)
    pooled = (h2 * weight[:, None]).sum(0) / max(1., weight.sum())
    return float(np.tanh(pooled @ w['W4'] + w['b4'])[0])
