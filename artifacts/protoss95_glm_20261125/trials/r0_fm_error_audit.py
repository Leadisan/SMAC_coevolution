"""Forward-model error audit on the first divergence beat of the games that H1 won and H2 lost (L-7, sh1 games 1..600).

  r0_fm_error_audit.py            (no SC2; writes trials/logs/r0_fm_error_audit.md and .json)

H1 (the forward model compares G's plan with the neural plan over 64 loops, no search) won 506 of the 600 games; H2
(the same plus two passes of joint beam search, beam 3, top-2 seeds, threshold 12) won 287. In 238 games H1 won and
H2 lost; SAMPLE of them are drawn with a fixed seed. In each game the first beat is located at which the two runs
executed different commands; before it both runs executed the same commands, and the public state is compared at that
beat. At that beat, from the public state recorded by H1's run and nothing else:
  predicted   rl_v3.fm_runtime.ForwardModel(length=64) as the hybrid policy uses it. The enemy-cooldown belief is
              rebuilt from the beats since the takeover; each plan (H1's and H2's) is projected 64 loops for both
              cooldown samples (averaged) with ForwardModel.simulate. Taken from each projection: the change of the
              allies' HP + shields, the change of the HP + shields of the enemies visible at the beat, their difference,
              and the deaths it projects. The forward model's own value of each plan comes from ForwardModel.choose with
              the two plans as seeds and no search (the value function does not depend on the search parameters).
  realized    the public state recorded 8 beats later (8 x step_mul 8 = 64 game loops) in each run; when the game
              ended earlier, the last recorded state. The same enemies as at the beat are counted (all the forward
              model knows); an enemy that is no longer visible counts as dead unless an ally died too, in which case
              it may merely be unseen and the game is left out of the statistics. The final outcomes are known by the
              selection: H1's game is a win, H2's game a loss.
Reported: Pearson and Spearman correlations, sign accuracies, whether the forward model preferred the plan that really
was better inside the window, and a table of the typical misjudgments.
"""
import gzip
import json
import random
import sys
from pathlib import Path

import numpy as np
from scipy.stats import pearsonr, spearmanr

STUDY = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(STUDY))
from rl_v3.fm_runtime import ForwardModel, pack   # noqa: E402  (importing rl_v3 starts nothing)

RUNS = {'H1': STUDY / 'rl_v3/runs/hybrid_g22/sh1_H1', 'H2': STUDY / 'rl_v3/runs/hybrid_g22/sh1_H2'}
SAMPLE, SEED, WINDOW, EPS, LARGE = 50, 0, 8, 5., 50.
PLANS = ('h1', 'h2')


def played(root):
    return {int(path.parent.name[1:5]): path.parent for path in sorted(root.glob('w*/g[0-9][0-9][0-9][0-9]_m[0-9][0-9]/result.json'))}


def read_trace(folder):
    with gzip.open(folder / 'public_trace.jsonl.gz', 'rt') as stream:
        return [json.loads(line) for line in stream]


def hp(state):
    own = sum(u['health'] + u.get('shield', 0.) for u in state['allies'].values() if u['alive'])
    foe = sum(e['health'] + e.get('shield', 0.) for e in state['visible_enemies'].values() if e['alive'])
    return float(own), float(foe)


def sign(value, dead=EPS):
    return 0 if abs(value) <= dead else (1 if value > 0 else -1)


def compact(plan):
    return ' '.join('%x' % int(x) for x in plan)


def units(state):
    return {(side, key): (u['alive'], tuple(u.get('position') or (0., 0.)), u['health'], u.get('shield', 0.))
            for side in ('allies', 'visible_enemies') for key, u in state[side].items()}


def audit(position, folders, fm):
    traces = {name: read_trace(folders[name][position]) for name in RUNS}
    commands = {name: np.array([row['exec_action'] for row in rows], np.int64) for name, rows in traces.items()}
    n = min(len(commands['H1']), len(commands['H2']))
    differing = np.flatnonzero((commands['H1'][:n] != commands['H2'][:n]).any(axis=1))
    if not len(differing):
        return None
    t = int(differing[0])
    first, second = traces['H1'][t]['payload']['state'], traces['H2'][t]['payload']['state']
    takeover = next((i for i, row in enumerate(traces['H1']) if row['combat_started']), 0)
    fm.reset()
    cooldowns, follow = np.zeros((2, 5)), np.full(5, -1, np.int32)
    for row in traces['H1'][takeover:t + 1]:               # the belief the hybrid policy had when it decided at t
        if row['payload']['state']['visible_enemies']:
            cooldowns, follow = fm.estimator.update(row['payload']['state'])
    raw, plans = pack(first, 'protoss'), {name: [int(x) for x in commands[name][t]] for name in RUNS}
    own_now, foe_now = hp(first)
    known = set(first['visible_enemies'])                    # the enemies the forward model knows at this beat
    known_tags = {first['visible_enemies'][k]['tag'] for k in known}
    alive = dict(own=sum(u['alive'] for u in first['allies'].values()), foe=len(known))
    predicted = {name: dict(delta=[], own=[], foe=[], deaths_own=[], deaths_foe=[], value=0.) for name in RUNS}
    for sample in range(2):
        start = raw.copy()
        start[5:, 4] = cooldowns[sample]
        for name, plan in plans.items():
            board = fm.simulate(start, plan, follow)
            living = (board[:, 2] > 0) & (board[:, 6] > 0)
            own, foe = float(board[:5, 2].sum() + board[:5, 3].sum()), float(board[5:, 2].sum() + board[5:, 3].sum())
            predicted[name]['delta'].append(own - foe - (own_now - foe_now))
            predicted[name]['own'].append(own - own_now)
            predicted[name]['foe'].append(foe - foe_now)
            predicted[name]['deaths_own'].append(alive['own'] - int(living[:5].sum()))
            predicted[name]['deaths_foe'].append(alive['foe'] - int(living[5:].sum()))
    _, info = fm.choose(first, [plans['H1'], plans['H2']], [0., 0.])
    for k, name in enumerate(RUNS):
        predicted[name]['value'] = float(info['seed_scores'][k])
        for key in ('delta', 'own', 'foe', 'deaths_own', 'deaths_foe'):
            predicted[name][key] = float(np.mean(predicted[name][key]))
    realized = {}
    for name, rows in traces.items():
        index = min(t + WINDOW, len(rows) - 1)
        state = rows[index]['payload']['state']
        visible = state['visible_enemies']
        present = [e for e in visible.values() if e['alive'] and e['tag'] in known_tags]
        own = sum(u['health'] + u.get('shield', 0.) for u in state['allies'].values() if u['alive'])
        allies_lost = alive['own'] - sum(u['alive'] for u in state['allies'].values())
        foe = sum(e['health'] + e.get('shield', 0.) for e in present)
        realized[name] = dict(delta=own - foe - (own_now - foe_now), own=own - own_now, foe=foe - foe_now, reached=index == t + WINDOW,
                              steps_after=len(rows) - 1 - t, deaths_own=allies_lost, deaths_foe=len(known_tags) - len(present),
                              joined=sum(1 for e in visible.values() if e['alive'] and e['tag'] not in known_tags),
                              uncertain=len(present) < len(known_tags) and allies_lost > 0)
    return dict(game=position + 1, beat=t, steps_h1=len(traces['H1']), steps_h2=len(traces['H2']), same_state=units(first) == units(second),
                takeover=takeover, alive=alive, plans=plans, pred_h1=predicted['H1'], pred_h2=predicted['H2'],
                real_h1=realized['H1'], real_h2=realized['H2'])


def classify(row):
    """The way the forward model went wrong at this beat (first match wins), with flags for the horizon and the deaths."""
    dp = row['pred_h1']['delta'] - row['pred_h2']['delta']           # predicted advantage of H1's plan over H2's
    dr = row['real_h1']['delta'] - row['real_h2']['delta']           # realized 64 loops later
    vp = row['pred_h1']['value'] - row['pred_h2']['value']
    flat = max(abs(row['pred_' + p]['delta']) for p in PLANS) <= EPS and max(abs(row['real_' + p]['delta']) for p in PLANS) <= EPS
    deaths = any(abs(row['pred_' + p][key] - row['real_' + p][key]) > 0 for p in PLANS for key in ('deaths_own', 'deaths_foe'))
    error = max(abs(row['pred_' + p]['delta'] - row['real_' + p]['delta']) for p in PLANS)
    if not row['same_state']:
        kind = 'T0 两局在该拍状态不一致（不计入统计）'
    elif flat:
        kind = 'T1 64 loop 内无接敌：两方案血盾都不变，前推无信息'
    elif sign(dr) == 0:
        kind = 'T2 后果晚于 64 loop：8 拍后两方案血盾差相同'
    elif sign(dp) != sign(dr) or sign(vp) != sign(dr):
        kind = 'T3 排序反转：前推看好 H2 方案，64 loop 内实为更差'
    elif deaths and error >= LARGE:
        kind = 'T4a 排序正确，击杀时点与幅度都错'
    elif deaths:
        kind = 'T4b 排序正确，击杀时点错（谁在 64 loop 内倒下）'
    elif error >= LARGE:
        kind = 'T5 排序正确，幅度失真（≥50 血盾）'
    else:
        kind = 'T6 排序与幅度均正确'
    return dict(kind=kind, horizon=sign(dr) < 0, dp=dp, dr=dr, vp=vp, error=error, deaths=deaths)


def core(usable):
    """The headline numbers of one sample of audited games (same plan difference H1 - H2 everywhere)."""
    n = len(usable)
    dp = np.array([r['pred_h1']['delta'] - r['pred_h2']['delta'] for r in usable])
    dr = np.array([r['real_h1']['delta'] - r['real_h2']['delta'] for r in usable])
    vp = np.array([r['pred_h1']['value'] - r['pred_h2']['value'] for r in usable])
    decided = np.abs(dr) > EPS
    spread = n > 2 and dp.std() > 0 and dr.std() > 0
    return dict(n=n, fm_h2=int((vp < 0).sum()), real_h1=int((dr > EPS).sum()), real_h2=int((dr < -EPS).sum()), tie=int(n - int(decided.sum())),
                pearson=pearsonr(dp, dr)[0] if spread else float('nan'), spearman=spearmanr(dp, dr)[0] if spread else float('nan'),
                decided=int(decided.sum()), sign_ok=int(sum(sign(a) == sign(b) for a, b in zip(dp[decided], dr[decided]))),
                dp=float(dp.mean()), dr=float(dr.mean()), mae=float(np.mean(np.abs(dp - dr))), both_ok=int(((vp > 0) & (dr > EPS)).sum()))


def main():
    folders = {name: played(root) for name, root in RUNS.items()}

    def won(name, position):
        return json.loads((folders[name][position] / 'result.json').read_text())['episode']['outcome'] == 'win'

    both = sorted(k for k in folders['H1'] if k in folders['H2'])
    won_lost = [k for k in both if won('H1', k) and not won('H2', k)]
    sample = sorted(random.Random(SEED).sample(won_lost, SAMPLE))
    fm = ForwardModel('protoss', length=64, passes=0, threshold=0., beam=3, joint=0)
    rows = [r for r in (audit(position, folders, fm) for position in sample) if r is not None]
    same = [r for r in rows if r['same_state']]
    usable = [r for r in same if not (r['real_h1']['uncertain'] or r['real_h2']['uncertain'])]
    n = len(usable)
    pairs = [(r, p) for r in usable for p in PLANS]
    column = lambda source, key: np.array([source(r, p)[key] for r, p in pairs])   # noqa: E731
    pred, real = column(lambda r, p: r['pred_' + p], 'delta'), column(lambda r, p: r['real_' + p], 'delta')
    pred_own, real_own = column(lambda r, p: r['pred_' + p], 'own'), column(lambda r, p: r['real_' + p], 'own')
    pred_foe, real_foe = column(lambda r, p: r['pred_' + p], 'foe'), column(lambda r, p: r['real_' + p], 'foe')
    dp = np.array([r['pred_h1']['delta'] - r['pred_h2']['delta'] for r in usable])
    dr = np.array([r['real_h1']['delta'] - r['real_h2']['delta'] for r in usable])
    vp = np.array([r['pred_h1']['value'] - r['pred_h2']['value'] for r in usable])
    decided = np.abs(dr) > EPS
    kinds = [classify(r) for r in usable]
    early = sum(1 for r in usable if not (r['real_h1']['reached'] and r['real_h2']['reached']))
    joined = sum(1 for r in usable if r['real_h1']['joined'] or r['real_h2']['joined'])
    single = [(r, p) for r, p in pairs if abs(r['real_' + p]['delta']) > EPS]
    single_ok = sum(sign(r['pred_' + p]['delta']) == sign(r['real_' + p]['delta']) for r, p in single)
    pair_ok = int(sum(sign(a) == sign(b) for a, b in zip(dp[decided], dr[decided])))
    value_ok = int(sum(sign(a) == sign(b) for a, b in zip(vp[decided], dr[decided])))
    fm_prefers_h1, real_prefers_h1 = vp > 0, dr > EPS
    cells = {(True, True): '评分与窗口内实际一致：前推并未看错，是 H2 的搜索没有采纳 H1 的方案（候选遗漏、阈值或先验），或两方案评分接近',
             (True, False): '窗口内 H2 的方案确实占优：64 loop 的眼界看不到终局',
             (False, True): '前推在 64 loop 内就判错：模型误差',
             (False, False): '评分与窗口内实际一致（都偏向 H2 方案），但窗口内的优势没有保持到终局'}
    table = {}
    for r, k in zip(usable, kinds):
        entry = table.setdefault(k['kind'], dict(n=0, early=0, horizon=0, joined=0, error=[], beat=[]))
        entry['n'] += 1
        entry['early'] += not (r['real_h1']['reached'] and r['real_h2']['reached'])
        entry['horizon'] += k['horizon']
        entry['joined'] += bool(r['real_h1']['joined'] or r['real_h2']['joined'])
        entry['error'].append(k['error'])
        entry['beat'].append(r['beat'] - r['takeover'])
    stats = lambda a, b: '%.3f | %.3f | %.1f' % (pearsonr(a, b)[0], spearmanr(a, b)[0], float(np.mean(np.abs(a - b))))   # noqa: E731
    lines = ['# Forward-model error audit: first divergence of the games H1 won and H2 lost, sh1 games 1..600', '',
             'Sample: %d of the %d games that H1 won and H2 lost (seed %d). %d have a divergence beat with the same public state in both runs; '
             'in %d of them the fate of every enemy known at that beat is certain inside the window, and only these are counted.' % (
                 len(rows), len(won_lost), SEED, len(same), n),
             'Predicted = ForwardModel(length=64).simulate of H1\'s and H2\'s executed plans from the public state of that beat (both cooldown belief samples, averaged); '
             'realized = the recorded state 8 beats (64 game loops) later in each run, counting the enemies visible at the beat. '
             'The divergence comes a median of %d beats after the takeover.' % int(np.median([r['beat'] - r['takeover'] for r in usable])),
             'A run ended inside the window in %d of %d games (its last recorded state is used); enemies not yet seen at the beat entered vision inside the window in %d games.' % (
                 early, n, joined), '',
             '## Predicted against realized changes over the 64 loops (each plan of each game is one pair)', '',
             '| 量（HP + 护盾） | 预测均值 | 实际均值 | Pearson | Spearman | 平均绝对误差 |', '|---|---:|---:|---:|---:|---:|',
             '| 我方血盾变化 | %+.1f | %+.1f | %s |' % (pred_own.mean(), real_own.mean(), stats(pred_own, real_own)),
             '| 已知敌方血盾变化 | %+.1f | %+.1f | %s |' % (pred_foe.mean(), real_foe.mean(), stats(pred_foe, real_foe)),
             '| 血盾分差变化（我 − 敌） | %+.1f | %+.1f | %s |' % (pred.mean(), real.mean(), stats(pred, real)),
             '| 逐局方案差 (H1 − H2) 的血盾分差变化 | %+.1f | %+.1f | %s |' % (dp.mean(), dr.mean(), stats(dp, dr)),
             '| 逐局方案差 (H1 − H2)：前推自身评分 对 实际血盾分差变化 | %+.1f | %+.1f | %s |' % (vp.mean(), dr.mean(), stats(vp, dr)), '',
             '## Sign accuracy', '',
             '| 口径 | 正确 / 总数 | 正确率 |', '|---|---:|---:|',
             '| 单方案：预测变化的符号 = 实际符号（只计实际变化超过 %.0f 的） | %d / %d | %.0f%% |' % (EPS, single_ok, len(single), 100 * single_ok / max(1, len(single))),
             '| 逐局方案差：预测 (H1 − H2) 的符号 = 实际符号（实际有差异的局） | %d / %d | %.0f%% |' % (pair_ok, int(decided.sum()), 100 * pair_ok / max(1, int(decided.sum()))),
             '| 逐局方案差：前推评分 (H1 − H2) 的符号 = 实际符号 | %d / %d | %.0f%% |' % (value_ok, int(decided.sum()), 100 * value_ok / max(1, int(decided.sum()))), '',
             '## Did the forward model prefer the plan that really was better inside 64 loops?', '',
             '| 前推评分更看好 | 64 loop 内实际更好 | 局数 | 含义 |', '|---|---|---:|---|']
    for fm_h1 in (True, False):
        for real_h1 in (True, False):
            lines.append('| %s | %s | %d | %s |' % ('H1 的方案（最终获胜）' if fm_h1 else 'H2 的方案（最终落败）',
                         'H1 的方案' if real_h1 else 'H2 的方案（或无差异）',
                         int(((fm_prefers_h1 == fm_h1) & (real_prefers_h1 == real_h1)).sum()), cells[(fm_h1, real_h1)]))
    lines += ['', 'Inside the 64-loop window H2\'s plan was really ahead (by more than %.0f HP+shields) in %d of %d games; the forward model\'s value preferred H2\'s plan in %d.' % (
        EPS, int((dr < -EPS).sum()), n, int((vp < 0).sum())), '',
        '## Typical misjudgments (one class per game, first match wins)', '',
        '| 类型 | 局数 | 窗口内有对局提前结束 | 64 loop 内实为 H2 方案占优 | 窗口内有原先未见的敌人进入视野 | 平均最大幅度误差（血盾） | 分岔拍距接管拍的中位数 |',
        '|---|---:|---:|---:|---:|---:|---:|']
    for kind, entry in sorted(table.items()):
        lines.append('| %s | %d | %d | %d | %d | %.1f | %d |' % (kind, entry['n'], entry['early'], entry['horizon'], entry['joined'],
                                                             float(np.mean(entry['error'])), int(np.median(entry['beat']))))
    lines += ['', 'Projected deaths (either side, either plan) differ from the recorded deaths inside the window in %d of %d games.' % (sum(k['deaths'] for k in kinds), n), '',
              '## Examples: the 15 largest realized advantages and the 5 smallest (plans as five action ids, a = 10)', '',
              '| 局 | 拍 | 存活 我/已知敌 | H1 方案 | H2 方案 | 预测 Δ H1 / H2 | 实际 Δ H1 / H2 | 前推评分 H1 / H2 | 类型 |', '|---|---:|---|---|---|---:|---:|---:|---|']
    order = sorted(range(n), key=lambda i: -abs(kinds[i]['dr']))
    for i in order[:15] + order[-5:]:
        r = usable[i]
        lines.append('| %d | %d | %d/%d | %s | %s | %+.0f / %+.0f | %+.0f / %+.0f | %+.0f / %+.0f | %s |' % (
            r['game'], r['beat'], r['alive']['own'], r['alive']['foe'], compact(r['plans']['H1']), compact(r['plans']['H2']),
            r['pred_h1']['delta'], r['pred_h2']['delta'], r['real_h1']['delta'], r['real_h2']['delta'], r['pred_h1']['value'], r['pred_h2']['value'], kinds[i]['kind']))
    # Control: the same procedure on games that H1 and H2 both won, to separate "the forward model always favours the
    # searched plan" from "it misjudges exactly the games that were lost".
    both_won = [k for k in both if won('H1', k) and won('H2', k)]
    control = sorted(random.Random(SEED + 1).sample(both_won, SAMPLE))
    control_rows = [r for r in (audit(position, folders, fm) for position in control) if r is not None]
    control_usable = [r for r in control_rows if r['same_state'] and not (r['real_h1']['uncertain'] or r['real_h2']['uncertain'])]
    main_core, control_core = core(usable), core(control_usable)
    lines += ['## Control: the same procedure on games that H1 and H2 both won', '',
              '| 量 | 主样本（H1 胜、H2 负，%d 局） | 对照组（都胜，%d 局可用，共 %d 局，种子 %d） |' % (main_core['n'], control_core['n'], len(both_won), SEED + 1),
              '|---|---:|---:|',
              '| 前推评分更看好 H2 的方案 | %d | %d |' % (main_core['fm_h2'], control_core['fm_h2']),
              '| 64 loop 内实际：H1 方案更好 / H2 方案更好 / 无差异 | %d / %d / %d | %d / %d / %d |' % (
                  main_core['real_h1'], main_core['real_h2'], main_core['tie'], control_core['real_h1'], control_core['real_h2'], control_core['tie']),
              '| 前推评分与窗口内实际一致（都看好 H1 方案） | %d | %d |' % (main_core['both_ok'], control_core['both_ok']),
              '| 逐局方案差 预测均值 → 实际均值（血盾） | %+.1f → %+.1f | %+.1f → %+.1f |' % (main_core['dp'], main_core['dr'], control_core['dp'], control_core['dr']),
              '| 逐局方案差 Pearson / Spearman | %.3f / %.3f | %.3f / %.3f |' % (
                  main_core['pearson'], main_core['spearman'], control_core['pearson'], control_core['spearman']),
              '| 逐局方案差符号正确率 | %d / %d | %d / %d |' % (main_core['sign_ok'], main_core['decided'], control_core['sign_ok'], control_core['decided']), '']
    text = '\n'.join(lines) + '\n'
    (STUDY / 'trials/logs/r0_fm_error_audit.md').write_text(text)
    (STUDY / 'trials/logs/r0_fm_error_audit.json').write_text(json.dumps(dict(sample=sample, games_h1_win_h2_loss=len(won_lost), rows=rows,
                                                                        classes=kinds, control=dict(sample=control, games_both_won=len(both_won),
                                                                                                    rows=control_rows, core=control_core)), indent=1))
    print(text)
    return 0


if __name__ == '__main__':
    sys.exit(main())
