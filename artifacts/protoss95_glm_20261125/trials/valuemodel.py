"""In-game win probability for the baseline deployment, from public state at one beat (logistic regression).

fit   : fit on baseline (s2_len64) games of the given panels, 5-fold cross-validation by game, save weights
show   : cross-validated enrichment of losses in the flagged set at each beat
"""
import json
import sys
from pathlib import Path

import numpy as np
from scipy.optimize import minimize

import lib
import valuefeat as V

HERE = lib.HERE
BEATS = (8, 10, 13, 16, 20, 24, 28, 32)
ROSTER_MAX = {'S': 160., 'Z': 150., 'C': 350.}


def rows_for(panels, arm='s2_len64'):
    out = []
    for s in panels:
        for g in lib.panel(s, arm):
            out.append((s, g['index'], g['outcome'] == 'win', g['roster'], g['rows']))
    return out


def design(games, beat):
    X, y, tag = [], [], []
    for s, idx, win, roster, rows in games:
        if len(rows) < beat or beat < 5 or not rows[beat - 1]['allies']:
            continue
        X.append(V.features(rows, beat, sum(ROSTER_MAX[c] for c in roster['comp']), roster['dispersed']))
        y.append(win)
        tag.append(s + '/%03d' % idx)
    return np.array(X, float), np.array(y, float), tag


class Model:
    def __init__(self, mean=None, std=None, w=None):
        self.mean, self.std, self.w = mean, std, w

    def fit(self, X, y, l2=1.0):
        self.mean, self.std = X.mean(0), X.std(0) + 1e-6
        Z = (X - self.mean) / self.std
        Z1 = np.hstack([Z, np.ones((len(Z), 1))])

        def obj(w):
            p = 1 / (1 + np.exp(-Z1 @ w))
            return -np.mean(y * np.log(p + 1e-9) + (1 - y) * np.log(1 - p + 1e-9)) + l2 / len(y) * (w[:-1] @ w[:-1])

        grad = lambda w: Z1.T @ (1 / (1 + np.exp(-Z1 @ w)) - y) / len(y) + np.r_[2 * l2 / len(y) * w[:-1], 0]
        self.w = minimize(obj, np.zeros(Z1.shape[1]), jac=grad, method='L-BFGS-B').x
        return self

    def predict(self, X):
        return 1 / (1 + np.exp(-(np.hstack([(X - self.mean) / self.std, np.ones((len(X), 1))]) @ self.w)))

    def dump(self):
        return dict(mean=self.mean.tolist(), std=self.std.tolist(), w=self.w.tolist(), names=V.NAMES)


def auc(y, p):
    order = np.argsort(p)
    y = y[order]
    n1 = y.sum()
    return 1 - (np.cumsum(y) * (1 - y)).sum() / (n1 * (len(y) - n1)) if 0 < n1 < len(y) else float('nan')


def main(cmd, panels, beat_list=BEATS, arm='s2_len64'):
    games = rows_for(panels.split(','), arm)
    rng = np.random.default_rng(0)
    result = {}
    for beat in beat_list:
        X, y, tag = design(games, beat)
        keys = sorted(set(tag))
        fold_of = {k: i % 5 for i, k in enumerate(rng.permutation(keys))}
        fold = np.array([fold_of[t] for t in tag])
        p = np.zeros(len(y))
        for f in range(5):
            p[fold == f] = Model().fit(X[fold != f], y[fold != f]).predict(X[fold == f])
        full = Model().fit(X, y)
        loss = y == 0
        a = auc(y, p)
        line = 'beat %2d  n=%4d losses=%3d  AUC %.3f |' % (beat, len(y), int(loss.sum()), a)
        for theta in (0.5, 0.7, 0.8, 0.9):
            flag = p < theta
            line += ' p<%.1f: %4.1f%% flagged, losses inside %3d (%2.0f%% of losses), wins inside %4d (%2.0f%% of wins) |' % (
                theta, 100 * flag.mean(), (flag & loss).sum(), 100 * (flag & loss).sum() / max(1, loss.sum()),
                (flag & ~loss).sum(), 100 * (flag & ~loss).sum() / max(1, (~loss).sum()))
        print(line)
        result[beat] = dict(model=full.dump(), auc=a, n=len(y), losses=int(loss.sum()))
    if cmd == 'fit':
        json.dump(dict(beats={str(k): v['model'] for k, v in result.items()}, panels=panels, arm=arm), open(HERE / 'scripts' / ('value_%s.json' % arm), 'w'))
        print('saved scripts/value_%s.json' % arm)


if __name__ == '__main__':
    main(sys.argv[1], sys.argv[2])
