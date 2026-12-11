"""nat1, games 1..1000: can the takeover beat tell in advance whether frozen G or PPO g22 will win a game?

  r0_routability_nat1.py            (needs scikit-learn: .venv-coevolution/bin/python)

The takeover beat of a game is the first beat at which frozen G's public scheduler reports 'combat', i.e. the beat
in which the neural policy acts for the first time. Before it every model executes G exactly, so it is one and the
same state for G, BC, g10 and g22; that is checked here (same takeover step and identical command prefix in the
three neural runs). A feature is built ONLY from that beat: the public payload recorded at it (g22's trial records,
rl_v3/runs/hybrid_g22/nat1_g22_neural) and the manifest's public opening parameters (spawn spacing, rosters). Nothing
observed, decided or scored after the beat is read; whole-game outcomes are labels only. Games that end before any
takeover are G's games for every model; they are counted as routed to G.

  features   opening parameters (spawn_*) | beat observation and history (the rest) | both
  models     logistic regression | shallow gradient boosting | a single depth-2 tree (a readable rule)
  protocol   strict 5-fold cross-validation stratified on the four outcome patterns (G win/lose x g22 win/lose);
             every regularisation choice (C, number of boosting rounds) is made by an inner 3-fold CV on the
             training part only; repeated with 5 fold assignments. Two heads per fold, P(G wins | beat) and
             P(g22 wins | beat); a held-out game is routed to g22 when its g22 head exceeds its G head.
Reports the held-out routed win total, the same-opening pairing with frozen G (912/1000) and g22 (875/1000), the
out-of-fold AUROC of both heads and of the two conditional questions, and calibration (Brier, ECE, reliability table).
Writes trials/logs/r0_routability_nat1.md and .json.
"""
import gzip
import itertools
import json
import math
import sys
import time
from pathlib import Path

import numpy as np
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import StratifiedKFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.tree import DecisionTreeClassifier, export_text

STUDY = Path(__file__).resolve().parent.parent
COUNT, FOLDS, REPEATS, GRID_HGB, GRID_LR = 1000, 5, 5, (50, 150), (0.01, 0.1, 1., 10.)
TYPES = ('Zealot', 'Stalker', 'Colossus')
RUNS = {'g22': STUDY / 'rl_v3/runs/hybrid_g22/nat1_g22_neural', 'BC': STUDY / 'rl_v3/runs/r0_nat1/bc_dagger1', 'g10': STUDY / 'rl_v3/runs/r0_nat1/ppo_g10'}
CELLS = [('集中·无巨像', False, False), ('集中·有巨像', False, True), ('分散·无巨像', True, False), ('分散·有巨像', True, True)]


def mcnemar(b, c):
    n = b + c
    return 1.0 if n == 0 else min(1.0, 2.0 * sum(math.comb(n, i) for i in range(min(b, c) + 1)) / 2 ** n)


def episode_folders(root):
    """manifest position -> episode folder of one played root (a retried slice lives in a directory like w15r1_0)."""
    return {int(path.name[1:5]): path for path in sorted(Path(root).glob('w*/g[0-9][0-9][0-9][0-9]_m[0-9][0-9]'))}


def opening_features(episode):
    """Public opening parameters of the manifest."""
    cfg, f = episode['episode_config'], {}
    pts = cfg['ally_start_positions']['item']
    pairs = [math.dist(a, b) for a, b in itertools.combinations(pts, 2)]
    f['spawn_spread_max'], f['spawn_spread_mean'] = max(pairs), sum(pairs) / len(pairs)
    for kind in ('ally', 'enemy'):
        team = cfg['team_gen'][kind + '_team']
        for t in TYPES:
            f['spawn_%s_%s' % (kind, t)] = team.count(t.lower())
    enemy = cfg.get('enemy_start_positions', {}).get('item', [])
    if enemy:
        near = [min(math.dist(a, e) for e in enemy) for a in pts]
        f['spawn_nearest_enemy'], f['spawn_mean_nearest_enemy'] = min(near), sum(near) / len(near)
    return f


def beat_features(state, previous, step):
    """The public payload of the takeover beat and the commands executed in the beat just before it; nothing else."""
    allies = [u for u in state['allies'].values() if u['alive']]
    enemies = [e for e in state['visible_enemies'].values() if e['alive']]
    f = dict(beat_game_loop=state['game_loop'], beat_step=step, steps_remaining=state['steps_remaining'])
    for t in TYPES:
        f['alive_ally_' + t], f['visible_enemy_' + t] = sum(u['type'] == t for u in allies), sum(e['type'] == t for e in enemies)
    f['alive_allies'], f['visible_enemies'] = len(allies), len(enemies)
    max_health, max_shield = sum(u['max_health'] for u in allies), sum(u['max_shield'] for u in allies)
    f['ally_health'], f['ally_shield'] = sum(u['health'] for u in allies), sum(u['shield'] for u in allies)
    f['ally_health_frac'], f['ally_shield_frac'] = f['ally_health'] / max_health, f['ally_shield'] / max_shield
    f['ally_effective_health'], f['enemy_effective_health'] = sum(u['effective_health'] for u in allies), sum(e['effective_health'] for e in enemies)
    f['enemy_share_of_visible_hp'] = f['enemy_effective_health'] / (f['ally_effective_health'] + f['enemy_effective_health'])
    f['hp_balance'] = (f['ally_effective_health'] - f['enemy_effective_health']) / (max_health + max_shield)
    own, foe = [u['position'] for u in allies], [e['position'] for e in enemies]
    if len(own) > 1:
        spread = [math.dist(a, b) for a, b in itertools.combinations(own, 2)]
        f['alive_spread_max'], f['alive_spread_mean'] = max(spread), sum(spread) / len(spread)
    if own and foe:
        distances = [math.dist(a, e) for a in own for e in foe]
        nearest = [min(math.dist(a, e) for e in foe) for a in own]
        f['min_dist'], f['mean_dist'] = min(distances), sum(distances) / len(distances)
        f['mean_nearest'], f['max_nearest'] = sum(nearest) / len(nearest), max(nearest)
    f['weapons_ready'] = sum(bool(u.get('weapon_ready')) for u in allies)
    f['lost_since_previous'] = sum(u.get('health_lost_since_previous_decision', 0) + u.get('shield_lost_since_previous_decision', 0) for u in allies)
    for action in range(1, 7):
        f['previous_command_%d' % action] = sum(int(x) == action for x in previous)
    return f


def collect(outcomes):
    """One row per game with a takeover beat: features, four outcomes, cell. Also the prefix agreement check."""
    manifest = json.loads((STUDY / 'trials/manifests/nat1.json').read_text())['episodes'][:COUNT]
    folders = {name: episode_folders(root) for name, root in RUNS.items()}
    rows, agreement = [], dict(takeover_step=0, command_prefix=0, compared=0)
    no_combat = dict(games=0, g_wins=0, g22_wins=0)
    for position in range(COUNT):
        game = position + 1
        played = {name: mapping[position] for name, mapping in folders.items()}
        with np.load(played['g22'] / 'episode.npz', allow_pickle=False) as data:
            combat, actions = data['combat_started'], data['actions']
        record = outcomes['games'][str(game)]
        if not combat.any():                                    # ended before any takeover: every model is G here
            no_combat['games'] += 1
            no_combat['g_wins'] += record['G']
            no_combat['g22_wins'] += record['g22']
            continue
        step = int(np.flatnonzero(combat)[0])
        for name in ('BC', 'g10'):
            with np.load(played[name] / 'episode.npz', allow_pickle=False) as data:
                other = int(np.flatnonzero(data['combat_started'])[0]) if data['combat_started'].any() else -1
                same = other == step and np.array_equal(data['actions'][:step], actions[:step])
            agreement['compared'] += 1
            agreement['takeover_step'] += other == step
            agreement['command_prefix'] += bool(same)
        with gzip.open(played['g22'] / 'public_trace.jsonl.gz', 'rt') as stream:
            trace = [json.loads(line) for line in itertools.islice(stream, step + 1)]
        assert trace[step]['combat_started'] and trace[step]['g_phase'] == 'combat'
        assert step == 0 or not trace[step - 1]['combat_started']
        previous = [int(x) for x in trace[step - 1]['exec_action']] if step else []       # the beat BEFORE the takeover
        feature = opening_features(manifest[position])
        feature.update(beat_features(trace[step]['payload']['state'], previous, step))
        shape = outcomes['shape'][str(game)]
        rows.append(dict(game=game, features=feature, outcomes=record, dispersed=shape['dispersed'], colossus=shape['colossus'], step=step))
    return rows, agreement, no_combat


def ece(score, label, bins=10):
    total = 0.
    for low, high in zip(np.linspace(0., 1., bins + 1)[:-1], np.linspace(0., 1., bins + 1)[1:]):
        inside = (score >= low) & ((score < high) if high < 1 else (score <= high))
        if inside.any():
            total += inside.mean() * abs(label[inside].mean() - score[inside].mean())
    return float(total)


def make(family, value, seed):
    if family == 'lr':
        return make_pipeline(StandardScaler(), LogisticRegression(C=value, max_iter=3000))
    return HistGradientBoostingClassifier(max_depth=2, max_iter=value, learning_rate=0.05, min_samples_leaf=20, l2_regularization=1., random_state=seed)


def fit_head(x, y, family, seed):
    """One head on a training part; its regularisation is chosen by an inner 3-fold CV on that part only."""
    if family == 'tree':
        return DecisionTreeClassifier(max_depth=2, min_samples_leaf=40, random_state=0).fit(x, y)
    best, best_loss = None, float('inf')
    for value in GRID_LR if family == 'lr' else GRID_HGB:
        loss = []
        for train, valid in StratifiedKFold(3, shuffle=True, random_state=seed).split(x, y):
            p = np.clip(make(family, value, seed).fit(x[train], y[train]).predict_proba(x[valid])[:, 1], 1e-6, 1 - 1e-6)
            loss.append(-np.mean(y[valid] * np.log(p) + (1 - y[valid]) * np.log(1 - p)))
        if np.mean(loss) < best_loss:
            best, best_loss = value, float(np.mean(loss))
    return make(family, best, seed).fit(x, y)


def cross_validate(x, y_g, y_z, family, seed):
    """Out-of-fold probabilities of both heads; 5 folds stratified on the four outcome patterns."""
    pattern = y_g.astype(int) * 2 + y_z.astype(int)
    p_g, p_z = np.zeros(len(y_g)), np.zeros(len(y_g))
    for train, valid in StratifiedKFold(FOLDS, shuffle=True, random_state=seed).split(x, pattern):
        keep = x[train].std(axis=0) > 1e-9
        p_g[valid] = fit_head(x[train][:, keep], y_g[train], family, seed).predict_proba(x[valid][:, keep])[:, 1]
        p_z[valid] = fit_head(x[train][:, keep], y_z[train], family, seed).predict_proba(x[valid][:, keep])[:, 1]
    return p_g, p_z


def auroc(score, label):
    label = np.asarray(label, bool)
    return float('nan') if label.all() or not label.any() else float(roc_auc_score(label, score))


def evaluate(p_g, p_z, y_g, y_z, fixed):
    """Held-out routing of one repeat. fixed: (games, G wins) of the games without a takeover, always G's."""
    choose = p_z > p_g + 1e-12                           # ties keep the incumbent, frozen G
    routed = np.where(choose, y_z, y_g)
    rescued, lost = int(np.sum(choose & ~y_g & y_z)), int(np.sum(choose & y_g & ~y_z))
    keep_g = ~choose
    return dict(routed=int(routed.sum()) + fixed[1], to_g22=int(choose.sum()), rescued=rescued, lost=lost, net=rescued - lost, p=mcnemar(rescued, lost),
                rescued_vs_g22=int(np.sum(keep_g & y_g & ~y_z)), lost_vs_g22=int(np.sum(keep_g & ~y_g & y_z)),
                auroc_g=auroc(p_g, y_g), auroc_z=auroc(p_z, y_z), cond_lost=auroc(p_z[y_g], y_z[y_g]), cond_rescued=auroc(p_z[~y_g], y_z[~y_g]),
                brier_g=float(np.mean((p_g - y_g) ** 2)), brier_z=float(np.mean((p_z - y_z) ** 2)), ece_g=ece(p_g, y_g), ece_z=ece(p_z, y_z), choose=choose)


def main():
    started = time.time()
    outcomes = json.loads((STUDY / 'trials/logs/r0_nat1_outcomes.json').read_text())
    rows, agreement, no_combat = collect(outcomes)
    names = sorted({n for r in rows for n in r['features']})
    # A distance that is missing means no enemy was visible at the beat: farther than anything on the 32x32 map.
    far = [i for i, n in enumerate(names) if 'dist' in n or 'nearest' in n]
    x_all = np.array([[r['features'].get(n, np.nan) for n in names] for r in rows], float)
    x_all[:, far] = np.where(np.isnan(x_all[:, far]), 40., x_all[:, far])
    x_all = np.nan_to_num(x_all, nan=0., posinf=0., neginf=0.)
    no_enemy = int(sum(r['features'].get('visible_enemies', 0) == 0 for r in rows))
    y_g = np.array([r['outcomes']['G'] for r in rows], bool)
    y_z = np.array([r['outcomes']['g22'] for r in rows], bool)
    y_bc = np.array([r['outcomes']['BC'] for r in rows], bool)
    y_10 = np.array([r['outcomes']['g10'] for r in rows], bool)
    fixed = (no_combat['games'], no_combat['g_wins'])
    total_g, total_z, oracle = int(y_g.sum()) + fixed[1], int(y_z.sum()) + no_combat['g22_wins'], int(np.sum(y_g | y_z)) + fixed[1]
    opening = [i for i, n in enumerate(names) if n.startswith('spawn_')]
    beat = [i for i, n in enumerate(names) if not n.startswith('spawn_')]
    lines = ['# nat1 games 1..%d: routability of frozen G versus PPO g22 from the takeover beat' % COUNT, '',
             'The takeover beat is the first beat in which frozen G\'s public scheduler reports combat (the neural policy\'s first decision). '
             '%d games have one; %d ended before any takeover and are G\'s games for every model (G wins %d of them, counted as routed to G).' % (
                 len(rows), fixed[0], fixed[1]),
             'Before that beat every model executes G: same takeover step in %d/%d and identical command prefix in %d/%d comparisons of BC and g10 with g22.' % (
                 agreement['takeover_step'], agreement['compared'], agreement['command_prefix'], agreement['compared']),
             'Features: %d opening parameters (spawn spacing, rosters) and %d of the beat observation and the commands of the beat before it, %d in all. '
             'No enemy visible at the beat in %d games. Labels over all %d games: G %d, BC %d, g10 %d, g22 %d wins; oracle over G and g22 %d.' % (
                 len(opening), len(beat), len(names), no_enemy, COUNT, total_g, int(y_bc.sum()) + fixed[1], int(y_10.sum()) + fixed[1], total_z, oracle), '',
             'Protocol: %d-fold CV stratified on the four outcome patterns, inner 3-fold CV for every regularisation choice on the training part only, '
             '%d repeats with different fold assignments. A game is routed to g22 when P(g22 wins | beat) > P(G wins | beat), both out-of-fold.' % (FOLDS, REPEATS), '',
             '## Table: held-out routing (mean over %d repeats; min-max of the routed total)' % REPEATS, '',
             '| 特征 | 模型 | 留出路由总胜率 /1000（最小–最大） | 路由到 g22 的局数 | 对 G %d：救/丢/净/p | 对 g22 %d：救/丢/净/p | 占 oracle 差距（%d−%d=%d） | AUROC：G 胜 | g22 胜 | G 胜局中识别 g22 失手 | G 负局中识别 g22 救回 | Brier G / g22 | ECE G / g22 |' % (
                 total_g, total_z, oracle, total_g, oracle - total_g),
             '|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|']
    results, first_scores = [], {}
    mean = lambda values: float(np.mean(values))   # noqa: E731
    for label, columns in (('全部', opening + beat), ('仅开局参数', opening), ('仅该拍观测与历史', beat)):
        x = x_all[:, columns]
        for family, title in (('lr', 'Logistic 回归'), ('hgb', '浅层梯度提升'), ('tree', '单棵决策树（深度 2）')):
            runs = [evaluate(*cross_validate(x, y_g, y_z, family, seed), y_g, y_z, fixed) for seed in (range(1000, 1000 + REPEATS) if family != 'tree' else (0,))]
            key = 'rescued_vs_g22', 'lost_vs_g22'
            for run in runs:
                run['net_vs_g22'] = run['rescued_vs_g22'] - run['lost_vs_g22']
            pick = lambda k: [r[k] for r in runs]   # noqa: E731
            first_scores[(label, family)] = runs[0]['choose']
            results.append(dict(features=label, model=title, repeats=len(runs), routed=pick('routed'), to_g22=pick('to_g22'), rescued=pick('rescued'), lost=pick('lost'),
                                net=pick('net'), p=pick('p'), net_vs_g22=pick('net_vs_g22'), auroc_g=pick('auroc_g'), auroc_z=pick('auroc_z'),
                                cond_lost=pick('cond_lost'), cond_rescued=pick('cond_rescued'), brier_g=pick('brier_g'), brier_z=pick('brier_z'),
                                ece_g=pick('ece_g'), ece_z=pick('ece_z')))
            lines.append('| %s | %s | %.1f（%d–%d） | %.0f | %.1f / %.1f / %+.1f / %.3f | %.1f / %.1f / %+.1f | %.0f%% | %.3f | %.3f | %.3f | %.3f | %.4f / %.4f | %.3f / %.3f |' % (
                label, title, mean(pick('routed')), min(pick('routed')), max(pick('routed')), mean(pick('to_g22')), mean(pick('rescued')), mean(pick('lost')),
                mean(pick('net')), float(np.median(pick('p'))), mean(pick('rescued_vs_g22')), mean(pick('lost_vs_g22')), mean(pick('net_vs_g22')),
                100 * mean(pick('net')) / (oracle - total_g), mean(pick('auroc_g')), mean(pick('auroc_z')), mean(pick('cond_lost')), mean(pick('cond_rescued')),
                mean(pick('brier_g')), mean(pick('brier_z')), mean(pick('ece_g')), mean(pick('ece_z'))))
    rng = np.random.default_rng(0)
    boot = {}
    for family in ('lr', 'hgb'):
        choose = first_scores[('全部', family)]
        boot[family] = [int(np.percentile([int(np.sum(np.where(choose[idx], y_z[idx], y_g[idx]))) for idx in (
            rng.integers(0, len(rows), len(rows)) for _ in range(2000))], q)) for q in (2.5, 97.5)]
        boot[family] = [boot[family][0] + fixed[1], boot[family][1] + fixed[1]]
    lines += ['', 'Reference: always G = %d; always g22 = %d; oracle = %d. Game bootstrap (2000 resamples) of the first repeat with all features, 95%% interval: logistic %s, boosting %s.' % (
        total_g, total_z, oracle, boot['lr'], boot['hgb']), '']
    keep = x_all.std(axis=0) > 1e-9
    used = [n for n, k in zip(names, keep) if k]
    lines += ['## Readable single trees fitted on all %d games with a takeover beat (a description of the data, not a held-out score)' % len(rows), '']
    for title, y in (('P(G wins)', y_g), ('P(g22 wins)', y_z)):
        lines += [title + ':', '', '```', export_text(DecisionTreeClassifier(max_depth=2, min_samples_leaf=40, random_state=0).fit(x_all[:, keep], y),
                                                       feature_names=used, decimals=2).rstrip(), '```', '']
    p_g, p_z = cross_validate(x_all, y_g, y_z, 'hgb', 1000)
    score = p_z - p_g
    lines += ['## Reliability of the routing score P(g22 wins) − P(G wins), out-of-fold (boosting, all features, first repeat)', '',
              '| 按分数等分的十档（分数范围） | 局数 | 实际 g22 胜 − G 胜 | 路由到 g22 | 路由后胜局 | G 胜局 | g22 胜局 |', '|---|---:|---:|---:|---:|---:|---:|']
    for part in np.array_split(np.argsort(score), 10):
        pick = score[part] > 1e-12
        lines.append('| %+.3f … %+.3f | %d | %+d | %d | %d | %d | %d |' % (score[part].min(), score[part].max(), len(part), int(y_z[part].sum() - y_g[part].sum()),
                     int(pick.sum()), int(np.sum(np.where(pick, y_z[part], y_g[part]))), int(y_g[part].sum()), int(y_z[part].sum())))
    choose = score > 1e-12
    lines += ['', '## Four opening cells, same routing (held-out decisions of that repeat)', '',
              '| 格 | 局数 | G 胜 | g22 胜 | 路由到 g22 | 路由后胜 | 对 G：救 / 丢 / 净 |', '|---|---:|---:|---:|---:|---:|---:|']
    for cell, dispersed, colossus in CELLS:
        ids = np.array([r['dispersed'] == dispersed and r['colossus'] == colossus for r in rows])
        pick = choose[ids]
        lines.append('| %s | %d | %d | %d | %d | %d | %d / %d / %+d |' % (cell, ids.sum(), y_g[ids].sum(), y_z[ids].sum(), pick.sum(),
                     int(np.sum(np.where(pick, y_z[ids], y_g[ids]))), int(np.sum(pick & ~y_g[ids] & y_z[ids])), int(np.sum(pick & y_g[ids] & ~y_z[ids])),
                     int(np.sum(pick & ~y_g[ids] & y_z[ids]) - np.sum(pick & y_g[ids] & ~y_z[ids]))))
    lines += ['', 'Took %.0f s, %s.' % (time.time() - started, time.strftime('%F %T'))]
    text = '\n'.join(lines) + '\n'
    (STUDY / 'trials/logs/r0_routability_nat1.md').write_text(text)
    (STUDY / 'trials/logs/r0_routability_nat1.json').write_text(json.dumps(dict(games_with_beat=len(rows), no_combat=no_combat, agreement=agreement,
                                                                        feature_names=names, oracle=oracle, bootstrap=boot, results=results), indent=1))
    print(text)
    return 0


if __name__ == '__main__':
    sys.exit(main())
