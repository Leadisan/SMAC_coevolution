"""Why do games with a Colossus collapse under the pure neural policy? A read-only audit of a recorded evaluation.

  bc_colossus_audit.py <evaluation root> <weights.npz> [--md trials/bc_colossus_audit.md] [--all]

<evaluation root> is an rl_v3/evaluate.py run (p*/pairNNNN/{g,candidate}/episode.npz). No game is played.
1. Offline agreement with G on the pure-G frames of the Colossus games (policy run greedily with its own memory),
   split by unit type and by what G ordered.
2. The Colossus in the G game and in the candidate game of every pair: when it died, how often its weapon
   recharged (a shot proxy), how much it lost, and on the candidate's own trajectory where it disobeyed G's advice:
     safe firing spot  = it can hit a visible enemy and no visible enemy can hit it; G says stay (stop or attack)
                         and the candidate walks away                         -> "lost the safe firing spot"
     told to move      = G says move and the candidate stays (stop or attack); by what threatens it:
                         an enemy zealot in melee reach ("zealot adjacent"), an enemy Colossus in sight, otherwise stalkers
     told to stay      = it can be hit, G says stay and the candidate walks away
     ready but walked  = weapon ready and an enemy inside its reach, yet the candidate ordered a move (a shot forgone)
The distances use each pair's real weapon range and both radii.
"""
import collections
import json
import math
import sys
from itertools import combinations
from pathlib import Path

import numpy as np

STUDY = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(STUDY))
from rl_v3.numpy_inference import NumpyPolicy  # noqa: E402

# kind index -> (name, max hp, max shield, weapon range, radius)
KIND = {0: ('狂热者', 100., 50., .1, .5), 1: ('追猎者', 80., 80., 6., .625), 2: ('巨像', 200., 150., 7., 1.)}
COLOSSUS, ZEALOT = 2, 0
FRAME = ('allies', 'enemies', 'summary', 'global', 'legal', 'alive', 'enemy_mask', 'reset', 'valid', 'roles',
         'prev_base_action', 'prev_exec_action', 'enemy_roles', 'protected_mask')
ORDER = {0: '无操作', 1: '停', 2: '移动', 3: '移动', 4: '移动', 5: '移动'}
TYPES = ('狂热者', '追猎者', '巨像')


def class_of(a):
    return '攻击' if a >= 6 else ORDER.get(int(a), '其他')


def pairs_with_colossus(root):
    out = []
    for report in sorted(Path(root).glob('p*/report.json')):
        folder = report.parent
        manifest = json.loads((folder / 'manifest.json').read_text())
        for pair in json.loads(report.read_text())['pairs']:
            team = manifest['episodes'][pair['index'] - 1]['episode_config']['team_gen']['ally_team']
            if 'colossus' in team:
                out.append(dict(name='%s 第 %d 局' % (folder.name, pair['index']), seed=pair['sc2_seed'], folder=folder / ('pair%04d' % pair['index']),
                                g_win=pair['g']['outcome'] == 'win', c_win=pair['candidate']['outcome'] == 'win', g_steps=pair['g']['steps'], c_steps=pair['candidate']['steps']))
    return out


def audit(pair, policy):
    """Everything this script measures, for one pair."""
    out = dict(pair)
    with np.load(pair['folder'] / 'g' / 'episode.npz') as z:
        gd = {k: z[k] for k in FRAME}
        g_base, g_alive, g_legal, g_allies, g_mask = z['base_action'], z['alive'], z['legal'], z['allies'], z['enemy_mask']
    u = int(np.argmax(g_allies[0][:, COLOSSUS]))
    assert g_allies[0][u, COLOSSUS] == 1, 'the Colossus slot must be the unit flagged as Colossus at the first beat'
    out['slot'] = u
    # 1. agreement with G on the pure-G frames, by unit type and by G's order
    hidden, n, ok = None, collections.Counter(), collections.Counter()
    for t in range(len(g_base)):
        frame = policy.step({k: v[t:t + 1] for k, v in gd.items()}, hidden)
        hidden = frame['hidden']
        logits = frame['logits'][0].astype('float64').copy()
        logits[~g_legal[t]] = -1e18
        pick = logits.argmax(-1)
        for i in np.flatnonzero(g_alive[t]):
            kind = TYPES[int(np.argmax(g_allies[t, i, :3]))]
            hit = bool(pick[i] == g_base[t][i])
            for key in ((kind, class_of(int(g_base[t, i]))), (kind, '合计'), ('全队', '合计')):
                n[key] += 1
                ok[key] += hit
    out['agree'] = {k: (ok[k], n[k]) for k in n}
    # 2. the Colossus in both games
    for arm in ('g', 'candidate'):
        with np.load(pair['folder'] / arm / 'episode.npz') as z:
            allies, enemies, alive, legal, base, act, mask, outcomes = (z[k] for k in ('allies', 'enemies', 'alive', 'legal', 'base_action', 'actions', 'enemy_mask', 'outcomes'))
        T = len(alive)
        c = dict(death=next((t for t in range(T) if not alive[t, u]), None), shots=int(sum(outcomes[t, u, 6] > .5 for t in range(T))),
                 damage=-sum(outcomes[t, u, 1] * KIND[2][1] + outcomes[t, u, 2] * KIND[2][2] for t in range(T)), dev=collections.Counter(),
                 zeal_adj=0, zeal_adj_damage=0., zeal_adj_g=collections.Counter(), safe=0, safe_g=collections.Counter(), ready_walk=0, contact_units=0, contact_dev=0,
                 contact=0, exposure=0, edge=0., guard=0, beam=0, team_damage=0.)
        for t in range(T):
            if not alive[t, u]:
                continue
            px, py = allies[t, u, 3:5] * 32.
            foe = enemies[t, :, 3:5] * 32.
            ex, ey = foe[:, 0], foe[:, 1]
            kinds = enemies[t, :, 0:3].argmax(-1)
            distance = np.hypot(ex - px, ey - py)
            vis = mask[t]
            can_hit = any(vis[j] and distance[j] <= 7. + 1. + KIND[kinds[j]][4] for j in range(5))
            can_be_hit = any(vis[j] and distance[j] <= KIND[kinds[j]][3] + KIND[kinds[j]][4] + 1. for j in range(5))
            safe = can_hit and not can_be_hit
            zeal = any(vis[j] and kinds[j] == ZEALOT and distance[j] <= 1.6 + .35 for j in range(5))
            enemy_col = any(vis[j] and kinds[j] == COLOSSUS for j in range(5))
            lost = -(outcomes[t + 1, u, 1] * KIND[2][1] + outcomes[t + 1, u, 2] * KIND[2][2]) if t + 1 < T else 0.
            ours = np.flatnonzero(alive[t])
            c['team_damage'] += -sum(outcomes[t + 1, i, 1] * KIND[int(np.argmax(allies[t, i, :3]))][1] + outcomes[t + 1, i, 2] * KIND[int(np.argmax(allies[t, i, :3]))][2]
                                     for i in ours if t + 1 < T and outcomes[t + 1, i, 0] > .5)
            if any(vis[j] and distance[j] <= 10. for j in range(5)):
                reach = [KIND[kinds[j]][3] + KIND[kinds[j]][4] + 1. for j in range(5)]
                c['contact'] += 1
                c['exposure'] += sum(vis[j] and distance[j] <= reach[j] for j in range(5))
                c['edge'] += min(distance[j] - reach[j] for j in range(5) if vis[j])
                here = allies[t, u, 3:5] * 32.
                c['guard'] += sum(1 for i in ours if i != u and math.hypot(*(allies[t, i, 3:5] * 32. - here)) <= 3.)
                ecol = [j for j in range(5) if vis[j] and kinds[j] == COLOSSUS]
                if ecol:
                    gun = (ex[ecol[0]], ey[ecol[0]])
                    inside = [i for i in ours if math.hypot(allies[t, i, 3] * 32. - gun[0], allies[t, i, 4] * 32. - gun[1]) <= 7. + 1. + KIND[int(np.argmax(allies[t, i, :3]))][4]]
                    for a, b in combinations(inside, 2):
                        pa, pb = allies[t, a, 3:5] * 32., allies[t, b, 3:5] * 32.
                        span = math.hypot(*(pb - pa))
                        if span > .5 and abs((gun[0] - pa[0]) * (pb[1] - pa[1]) - (gun[1] - pa[1]) * (pb[0] - pa[0])) / span <= 1.6:
                            c['beam'] += 1
                            break
            if zeal:
                c['zeal_adj'] += 1
                c['zeal_adj_damage'] += max(0., lost)
                c['zeal_adj_g']['移动' if 2 <= base[t, u] <= 5 else '停或攻击'] += 1
            if safe:
                c['safe'] += 1
                c['safe_g']['移动' if 2 <= base[t, u] <= 5 else '停或攻击'] += 1
            if arm == 'candidate':
                in_contact = bool(legal[t][:, 6:].any())
                if in_contact:
                    for i in np.flatnonzero(alive[t]):
                        if i != u:
                            c['contact_units'] += 1
                            c['contact_dev'] += bool(base[t, i] != act[t, i])
                g, a = int(base[t, u]), int(act[t, u])
                stay = lambda x: x == 1 or x >= 6
                ready = bool(allies[t, u, 8] > .5 and allies[t, u, 7] * 32. <= 4.)
                if ready and can_hit and 2 <= a <= 5:
                    c['ready_walk'] += 1
                if g != a:
                    if safe and stay(g) and 2 <= a <= 5:
                        c['dev']['丢了安全射位'] += 1
                    elif 2 <= g <= 5 and stay(a):
                        c['dev']['贴脸时该动没动' if zeal else '敌巨像在场时该动没动' if enemy_col else '其它该动没动'] += 1
                    elif stay(g) and 2 <= a <= 5:
                        c['dev']['暴露时该留却走'] += 1
                    elif g >= 6 and a >= 6:
                        c['dev']['换目标'] += 1
                    else:
                        c['dev']['其它'] += 1
        out[arm] = c
    return out


def mean(c, key, per=None):
    total = sum(x[key] for x in c)
    if per is None:
        return total / len(c)
    base = sum(x[per] for x in c)
    return total / base if base else float('nan')


def main():
    args = sys.argv[1:]
    root, weights = Path(args[0]), args[1]
    md = args[args.index('--md') + 1] if '--md' in args else 'bc_colossus_audit.md'
    policy = NumpyPolicy.load(weights)
    pairs = pairs_with_colossus(root)
    rows = [audit(pair, policy) for pair in pairs]
    lost = sorted((r for r in rows if r['g_win'] and not r['c_win']), key=lambda r: r['name'])
    won = [r for r in rows if r['c_win']]
    for r in rows:
        for arm in ('g', 'candidate'):
            r[arm]['dev_total'] = sum(r[arm]['dev'].values())
    pct = lambda k, n: 100. * k / n if n else float('nan')
    kinds = ['丢了安全射位', '贴脸时该动没动', '敌巨像在场时该动没动', '其它该动没动', '暴露时该留却走', '换目标', '其它']
    L = []
    A = L.append
    A('# 含巨像对局的审计：%d 组配对里 G 胜 %d、纯神经胜 %d（丢 %d、救回 %d）' % (
        len(rows), sum(r['g_win'] for r in rows), sum(r['c_win'] for r in rows), len(lost), sum(r['c_win'] and not r['g_win'] for r in rows)))
    A('')
    A('只读 `%s` 的记录，模型 `%s`，没有新开一局。距离按双方真实武器射程加半径逐对计算；"开火"用武器冷却回落的可观察代理；'
      '"不听建议"指在纯神经自己的轨迹上它的命令与 G 当拍的建议不同。' % (root, weights))
    A('')
    A('## 1. 巨像和队友各自的离线复现率（在 %d 局纯 G 对局上，模型带自己的记忆）' % len(rows))
    A('')
    A('| 单位 | 攻击 | 停 | 移动 | 合计 |')
    A('|---|---:|---:|---:|---:|')
    for kind in TYPES + ('全队',):
        cells = []
        for cls in ('攻击', '停', '移动', '合计'):
            k, n = (0, 0)
            for r in rows:
                if (kind, cls) in r['agree']:
                    k += r['agree'][(kind, cls)][0]
                    n += r['agree'][(kind, cls)][1]
            cells.append('%.1f%%（%d）' % (pct(k, n), n) if n else '—')
        A('| %s | %s |' % (kind, ' | '.join(cells)))
    A('')
    A('## 2. 巨像本人的处境：接敌期间（10 格内有可见敌人）')
    A('')
    A('| 巨像所在的对局 | 对局数 | 巨像阵亡 | 开火 / 局 | 掉血 / 局 | 接敌拍 / 局 | 同时够得着它的敌人数 | 离最近敌人射程边缘 | 3 格内队友数 | 排在敌巨像射线上的拍 / 局 | 占全队掉血 |')
    A('|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|')
    groups = [('G 的那一局', [r['g'] for r in rows]), ('纯神经的那一局', [r['candidate'] for r in rows]),
              ('纯神经赢的 %d 局' % len(won), [r['candidate'] for r in won]), ('纯神经输的 %d 局' % len(lost), [r['candidate'] for r in lost]),
              ('G 在纯神经输的那 %d 局' % len(lost), [r['g'] for r in lost])]
    for name, c in groups:
        A('| %s | %d | %d | %.1f | %.0f | %.1f | %.2f | %+.2f | %.2f | %.2f | %.0f%% |' % (
            name, len(c), sum(x['death'] is not None for x in c), mean(c, 'shots'), mean(c, 'damage'), mean(c, 'contact'), mean(c, 'exposure', 'contact'),
            mean(c, 'edge', 'contact'), mean(c, 'guard', 'contact'), mean(c, 'beam'),
            pct(sum(x['damage'] for x in c), sum(x['team_damage'] for x in c))))
    A('')
    A('"离最近敌人射程边缘"为正是站在所有敌人射程之外；"排在敌巨像射线上的拍"指我方至少两个单位在敌巨像射程内且与它在同一条线上。')
    A('')
    A('G 自己的做法：在"能打到别人、别人打不到它"的安全射位上让巨像移动的占 %.0f%%（%d 拍）；敌狂热者贴脸时让巨像移动的占 %.0f%%（%d 拍）。' % (
        pct(sum(x['safe_g']['移动'] for x in (r['g'] for r in rows)), sum(sum(x['safe_g'].values()) for x in (r['g'] for r in rows))),
        sum(sum(x['safe_g'].values()) for x in (r['g'] for r in rows)),
        pct(sum(x['zeal_adj_g']['移动'] for x in (r['g'] for r in rows)), sum(sum(x['zeal_adj_g'].values()) for x in (r['g'] for r in rows))),
        sum(sum(x['zeal_adj_g'].values()) for x in (r['g'] for r in rows))))
    A('')
    A('## 3. 纯神经那一局里，巨像不听 G 建议的拍（每局）')
    A('')
    A('| 纯神经结果 | 不听合计 | ' + ' | '.join(kinds) + ' | 就绪能打却走开 | 敌狂热者贴脸的拍 | 队友不听建议的比例 |')
    A('|---|---:|' + '---:|' * len(kinds) + '---:|---:|---:|')
    for name, group in (('赢的 %d 局' % len(won), won), ('输的 %d 局' % len(lost), lost)):
        c = [r['candidate'] for r in group]
        if c:
            A('| %s | %.1f | %s | %.1f | %.1f | %.1f%% |' % (
                name, mean(c, 'dev_total'), ' | '.join('%.1f' % (sum(x['dev'][k] for x in c) / len(c)) for k in kinds),
                mean(c, 'ready_walk'), mean(c, 'zeal_adj'), pct(sum(x['contact_dev'] for x in c), sum(x['contact_units'] for x in c))))
    A('')
    A('"敌巨像在场"只表示当时看得见敌巨像（镜像对局里双方阵容相同，所以它几乎总在场），分辨不出"躲射线"和一般重新站位。')
    A('')
    shown = lost if '--all' in args else lost[:5]
    A('## 4. G 胜而纯神经负的 %d 局%s' % (len(lost), '' if '--all' in args else '，按进程和序号列前 5 局'))
    A('')
    A('| 对局 | G 的巨像 | 纯神经的巨像 | 开火 G / 纯神经 | 掉血 G / 纯神经 | 同时够得着它的敌人数 G / 纯神经 | 3 格内队友 G / 纯神经 | 射线上的拍 G / 纯神经 | 丢了安全射位 | G 让动而它没动 | 贴脸的拍 |')
    A('|---|---|---|---|---|---|---|---|---:|---:|---:|')
    for r in shown:
        g, c = r['g'], r['candidate']
        A('| %s | %s | %s | %d / %d | %.0f / %.0f | %.2f / %.2f | %.2f / %.2f | %.1f / %.1f | %d | %d | %d / %d |' % (
            r['name'], '存活' if g['death'] is None else '第 %d 拍阵亡' % g['death'], '存活' if c['death'] is None else '第 %d 拍阵亡' % c['death'],
            g['shots'], c['shots'], g['damage'], c['damage'], mean([g], 'exposure', 'contact'), mean([c], 'exposure', 'contact'),
            mean([g], 'guard', 'contact'), mean([c], 'guard', 'contact'), mean([g], 'beam'), mean([c], 'beam'),
            c['dev']['丢了安全射位'], sum(c['dev'][k] for k in ('贴脸时该动没动', '敌巨像在场时该动没动', '其它该动没动')), g['zeal_adj'], c['zeal_adj']))
    gl, cl = [r['g'] for r in lost], [r['candidate'] for r in lost]
    cw = [r['candidate'] for r in won]
    agree = lambda cls: pct(sum(r['agree'][('巨像', cls)][0] for r in rows), sum(r['agree'][('巨像', cls)][1] for r in rows))
    A('')
    A('## 5. 结论')
    A('')
    A('- 丢了射程边缘驻停：不是。输局里"丢了安全射位"每局 %.1f 拍，"就绪能打却走开" %.1f 拍；纯神经的巨像开火并不少（输局每局 %.1f 次，G %.1f 次）。' % (
        sum(x['dev']['丢了安全射位'] for x in cl) / len(cl), mean(cl, 'ready_walk'), mean(cl, 'shots'), mean(gl, 'shots')))
    A('- 没有防敌巨像射线散开：不是。按同一口径，纯神经那边排在敌巨像射线上的拍每局 %.1f，G 那边 %.1f；只看输的 %d 局是 %.1f 对 %.1f。' % (
        mean([r['candidate'] for r in rows], 'beam'), mean([r['g'] for r in rows], 'beam'), len(lost), mean(cl, 'beam'), mean(gl, 'beam')))
    A('- 被敌狂热者贴脸没拉扯：不是。输局里贴脸的拍每局 %.1f（赢局 %.1f），贴脸时该动没动每局 %.1f。' % (
        mean(cl, 'zeal_adj'), mean(cw, 'zeal_adj'), sum(x['dev']['贴脸时该动没动'] for x in cl) / len(cl)))
    A('- 真正的失误是"G 让巨像挪动，它不挪"：G 让它移动、它却停在原地继续打的拍，输局每局 %.1f（赢局 %.1f）。巨像的移动命令离线复现率只有 %.1f%%，而"停"的复现率是 %.1f%%。' % (
        sum(sum(x['dev'][k] for k in ('贴脸时该动没动', '敌巨像在场时该动没动', '其它该动没动')) for x in cl) / len(cl),
        sum(sum(x['dev'][k] for k in ('贴脸时该动没动', '敌巨像在场时该动没动', '其它该动没动')) for x in cw) / len(cw), agree('移动'), agree('停')))
    A('- 后果：它站在原地被更多敌人够得着（输局里同时够得着它的敌人数 %.2f，G 在同一批对局里 %.2f），输的 %d 局里阵亡 %d 局（G %d 局），每局掉血 %.0f（G %.0f）。' % (
        mean(cl, 'exposure', 'contact'), mean(gl, 'exposure', 'contact'), len(lost), sum(x['death'] is not None for x in cl), sum(x['death'] is not None for x in gl),
        mean(cl, 'damage'), mean(gl, 'damage')))
    A('- 队友也有份：输局里队友不听 G 建议的比例 %.1f%%，赢局 %.1f%%。' % (
        pct(sum(x['contact_dev'] for x in cl), sum(x['contact_units'] for x in cl)), pct(sum(x['contact_dev'] for x in cw), sum(x['contact_units'] for x in cw))))
    if '--all' in args:
        A('')
        A('## 全部 %d 组' % len(rows))
        A('')
        for r in sorted(rows, key=lambda r: r['name']):
            g, c = r['g'], r['candidate']
            A('- %s（%s）：G 巨像 %s、开火 %d、掉血 %.0f；纯神经巨像 %s、开火 %d、掉血 %.0f；不听 %s' % (
                r['name'], '胜' if r['c_win'] else '负', '存活' if g['death'] is None else '第 %d 拍阵亡' % g['death'], g['shots'], g['damage'],
                '存活' if c['death'] is None else '第 %d 拍阵亡' % c['death'], c['shots'], c['damage'], dict(c['dev'])))
    text = '\n'.join(L) + '\n'
    Path(md).write_text(text)
    print(text)
    print('lines:', len(L))


if __name__ == '__main__':
    main()
