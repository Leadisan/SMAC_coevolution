"""Summarise a paired whole-game evaluation written by rl_v3/evaluate.py (frozen G vs a greedy full_team checkpoint).

  eval_bc_summary.py <evaluation root> [--md trials/eval_bc_summary.md] [--title TEXT]

<evaluation root> holds p1..p5, each with report.json, manifest.json and one directory per pair (g/ and candidate/
episode.npz: public features, G's orders `base_action`, the orders `actions` actually issued). Nothing is played here.

Phase at a beat is read from the public state: "in contact" when at least one living ally has a legal attack in the
G game, otherwise "before contact" (the mustering phase). The first difference is the first beat on which the
candidate issued an order different from G's on an identical public history.
"""
import collections
import json
import math
import sys
from itertools import combinations
from pathlib import Path

import numpy as np

TYPES = {0: 'zealot', 1: 'stalker', 2: 'colossus'}
NAMES = {0: 'noop', 1: 'stop', 2: 'north', 3: 'south', 4: 'east', 5: 'west'}
MOVES = {2, 3, 4, 5}


def kind(a):
    return 'attack' if a >= 6 else NAMES[int(a)]


def change(g, c):
    if g == c:
        return 'same'
    kg, kc = kind(g), kind(c)
    if kg == 'attack' and kc == 'attack':
        return '选靶（攻击对象不同）'
    if kg == 'attack':
        return '放弃攻击 → ' + kc
    if kc == 'attack':
        return '%s → 攻击' % kg
    if kg in MOVES and kc in MOVES:
        return '移动方向不同'
    if kg == 'stop':
        return '该停却走'
    if kc == 'stop':
        return '该走却停'
    return '%s → %s' % (kg, kc)


def short(change_text):
    for key in ('选靶', '放弃攻击', '移动方向', '该停却走', '该走却停'):
        if change_text.startswith(key):
            return key
    return change_text


def scattered(record):
    pos = record['episode_config']['ally_start_positions']['item']
    return max((math.dist(a, b) for a, b in combinations(pos, 2)), default=0.) > 6.0


def sign_test(rescued, lost):
    n = rescued + lost
    if not n:
        return 1.
    k = min(rescued, lost)
    return min(1., 2 * sum(math.comb(n, i) for i in range(k + 1)) / 2 ** n)


def table(header, rows):
    return ['| ' + ' | '.join(str(x) for x in header) + ' |', '|' + '|'.join('---' for _ in header) + '|'] + \
           ['| ' + ' | '.join(str(x) for x in r) + ' |' for r in rows]


def load(root):
    pairs = []
    for folder in sorted(Path(root).glob('p*')):
        if not (folder / 'report.json').is_file():
            continue
        report = json.loads((folder / 'report.json').read_text())
        manifest = json.loads((folder / 'manifest.json').read_text())
        for pair in report['pairs']:
            scene = manifest['episodes'][pair['index'] - 1]
            team = scene['episode_config']['team_gen']['ally_team']
            pairs.append(dict(process=folder.name, folder=folder, index=pair['index'], seed=pair['sc2_seed'], g=pair['g'], c=pair['candidate'],
                              prefix=pair['common_prefix'], status=report['status'], actor=report.get('actor_mode'),
                              dispersed=scattered(scene), stalkers=team.count('stalker'), zealots=team.count('zealot'), colossus=team.count('colossus')))
    return pairs


def first_difference(pair):
    """What the candidate did differently from G on the first beat where their orders differ (same public history)."""
    step = pair['prefix'].get('first_difference_step')
    if step is None:
        return None
    t = step - 1
    with np.load(pair['folder'] / ('pair%04d' % pair['index']) / 'candidate' / 'episode.npz') as z:
        base, act, alive, allies, legal = z['base_action'][t], z['actions'][t], z['alive'][t], z['allies'][t], z['legal'][t]
        beats = len(z['actions'])
    units = []
    for u in np.flatnonzero(alive & (base != act)):
        units.append(dict(unit=int(u), type=TYPES[int(np.argmax(allies[u, :3]))], g=int(base[u]), bc=int(act[u]), change=change(int(base[u]), int(act[u]))))
    return dict(beat=t, contact=bool(legal[:, 6:].any()), units=units, beats=beats)


def whole_game(pair):
    """Over the candidate's whole game: how often its orders differ from what G suggested on its own trajectory."""
    with np.load(pair['folder'] / ('pair%04d' % pair['index']) / 'candidate' / 'episode.npz') as z:
        base, act, alive, allies, legal = z['base_action'], z['actions'], z['alive'], z['allies'], z['legal']
        counts = collections.Counter()
        for t in range(len(act)):
            for u in np.flatnonzero(alive[t] & (base[t] != act[t])):
                counts[short(change(int(base[t, u]), int(act[t, u])))] += 1
        first_contact = next((t for t in range(len(legal)) if legal[t, :, 6:].any()), None)
        contact_diff = next((t for t in range(len(act)) if legal[t, :, 6:].any() and (alive[t] & (base[t] != act[t])).any()), None)
        contact_units = []
        if contact_diff is not None:
            c = contact_diff
            contact_units = [dict(unit=int(u), type=TYPES[int(np.argmax(allies[c, u, :3]))], g=int(base[c, u]), bc=int(act[c, u]), change=change(int(base[c, u]), int(act[c, u])))
                             for u in np.flatnonzero(alive[c] & (base[c] != act[c]))]
        first_death = next((t for t in range(len(alive)) if alive[t].sum() < 5), None)
        hp_left = float((allies[-1][:, 5] + allies[-1][:, 6]).sum())
    with np.load(pair['folder'] / ('pair%04d' % pair['index']) / 'g' / 'episode.npz') as z:
        g_alive = z['alive']
        g_first_death = next((t for t in range(len(g_alive)) if g_alive[t].sum() < 5), None)
        g_hp_left = float((z['allies'][-1][:, 5] + z['allies'][-1][:, 6]).sum())
        g_len = len(g_alive)
    return dict(diff_beats=int((alive & (base != act)).any(1).sum()), counts=counts, first_death=first_death, hp_left=hp_left,
                first_contact=first_contact, contact_diff=contact_diff, contact_units=contact_units,
                g_first_death=g_first_death, g_hp_left=g_hp_left, g_len=g_len)


def main():
    args = sys.argv[1:]
    root = args[0]
    md = args[args.index('--md') + 1] if '--md' in args else 'eval_bc_summary.md'
    title = args[args.index('--title') + 1] if '--title' in args else Path(root).name
    pairs = load(root)
    done = [p for p in pairs if 'prefix' in p]
    n = len(done)
    g_win = lambda p: p['g']['outcome'] == 'win'
    c_win = lambda p: p['c']['outcome'] == 'win'
    rescued = lambda P: sum(not g_win(p) and c_win(p) for p in P)
    lost = lambda P: sum(g_win(p) and not c_win(p) for p in P)

    def row(name, P):
        k = len(P)
        return [name, k, sum(g_win(p) for p in P), '%.1f%%' % (100 * sum(g_win(p) for p in P) / max(1, k)), sum(c_win(p) for p in P),
                '%.1f%%' % (100 * sum(c_win(p) for p in P) / max(1, k)), rescued(P), lost(P), '%+d' % (rescued(P) - lost(P)),
                '%.3f' % sign_test(rescued(P), lost(P))] if k else [name, 0, 0, '—', 0, '—', 0, 0, '—', '—']
    HEAD = ['组', '配对数', 'G 胜', 'G 胜率', '纯神经胜', '纯神经胜率', '救回', '丢胜', '净', '符号检验 p']
    out = []
    A = out.append
    actors = sorted({p['actor'] for p in done})
    A('# ' + title)
    A('')
    A('评估目录 `%s`，%d 组配对（%d 局），模式 %s。同一开局上冻结 G 与纯神经 full_team 贪心各下一局；这些开局此前未使用过。' % (root, n, 2 * n, '/'.join(str(a) for a in actors)))
    A('')
    A('## 胜率配对')
    A('')
    rows = [row('总体', done)]
    rows += [row('进程 ' + name, [p for p in done if p['process'] == name]) for name in sorted({p['process'] for p in done})]
    out += table(HEAD, rows)
    A('')
    rows = [row('分散出生', [p for p in done if p['dispersed']]), row('集中出生', [p for p in done if not p['dispersed']]),
            row('难子群：分散出生且追猎者 ≥ 3', [p for p in done if p['dispersed'] and p['stalkers'] >= 3]),
            row('分散出生且追猎者 ≤ 2', [p for p in done if p['dispersed'] and p['stalkers'] <= 2]),
            row('含巨像', [p for p in done if p['colossus']]), row('不含巨像', [p for p in done if not p['colossus']])]
    out += table(HEAD, rows)
    A('')
    # ------------------------------------------------------------------ divergence
    A('## 与 G 的首次分歧')
    A('')
    steps = sorted(p['prefix']['first_difference_step'] for p in done if p['prefix'].get('first_difference_step') is not None)
    never = [p for p in done if p['prefix'].get('first_difference_step') is None]
    reasons = collections.Counter(p['prefix']['end_reason'] for p in done)
    median = steps[len(steps) // 2] if len(steps) % 2 else (steps[len(steps) // 2 - 1] + steps[len(steps) // 2]) / 2 if steps else float('nan')
    out += table(['指标', '数值'], [
        ['在某一拍偏离了 G 的对局', '%d of %d' % (len(steps), n)],
        ['首次分歧拍（1 起）中位数', '%.1f' % median],
        ['前 10 拍就分歧', '%d (%.0f%%)' % (sum(s <= 10 for s in steps), 100 * sum(s <= 10 for s in steps) / max(1, n))],
        ['前 5 拍就分歧', '%d (%.0f%%)' % (sum(s <= 5 for s in steps), 100 * sum(s <= 5 for s in steps) / max(1, n))],
        ['从未偏离 G（整局命令完全相同）', '%d' % len(never)],
        ['分歧前一致的拍数：合计 / 中位数', '%d / %s' % (sum(p['prefix']['matched_decisions'] for p in done), '%.1f' % np.median([p['prefix']['matched_decisions'] for p in done]))],
        ['前缀结束时的情况', '，'.join('%s %d' % kv for kv in sorted(reasons.items(), key=lambda kv: -kv[1]))]])
    A('')
    hist = collections.Counter(('1–2' if s <= 2 else '3–5' if s <= 5 else '6–10' if s <= 10 else '11–20' if s <= 20 else '> 20') for s in steps)
    A('首次分歧拍的分布：' + '，'.join('%s 拍 %d 局' % (k, hist[k]) for k in ('1–2', '3–5', '6–10', '11–20', '> 20')) + '。')
    A('')
    firsts = [(p, first_difference(p)) for p in done]
    kinds = collections.Counter()
    for p, f in firsts:
        if f:
            for u in f['units']:
                kinds[(('交战期' if f['contact'] else '集结期'), short(u['change']))] += 1
    A('首次分歧里各个单位的动作类型（单位·次）：' + '，'.join('%s·%s %d' % (k[0], k[1], v) for k, v in sorted(kinds.items(), key=lambda kv: -kv[1])) + '。')
    A('')
    in_contact = [p for p, f in firsts if f and f['contact']]
    out += table(HEAD, [row('首次分歧发生在交战期（有人已有合法攻击目标）', in_contact), row('首次分歧发生在集结期（无合法攻击目标）', [p for p, f in firsts if f and not f['contact']])])
    A('')
    out += table(HEAD, [row('首次分歧在前 5 拍', [p for p in done if p['prefix'].get('first_difference_step') and p['prefix']['first_difference_step'] <= 5]),
                        row('首次分歧在 6–10 拍', [p for p in done if p['prefix'].get('first_difference_step') and 5 < p['prefix']['first_difference_step'] <= 10]),
                        row('首次分歧在 10 拍之后或从未分歧', [p for p in done if not p['prefix'].get('first_difference_step') or p['prefix']['first_difference_step'] > 10])])
    A('')
    all_units = collections.Counter()
    for p in done:
        all_units.update(whole_game(p)['counts'])
    total = sum(all_units.values())
    A('纯神经在全部 %d 局里与“G 在它自己的轨迹上的建议”不同的单位·拍共 %d 个，按类型：%s。' % (n, total, '，'.join('%s %d' % (k, v) for k, v in all_units.most_common())))
    A('')
    # ------------------------------------------------------------------ lost games
    A('## G 胜而纯神经负的对局：首次分歧逐局核查')
    A('')
    losses = [p for p in done if g_win(p) and not c_win(p)]
    losses.sort(key=lambda p: (p['process'], p['index']))
    A('共 %d 局。下面列出前 5 局（按进程与序号）。“阶段”按当拍公开状态判断：G 这边有存活单位存在合法攻击目标记为交战期，否则为集结期。' % len(losses))
    A('')
    for p in losses[:5]:
        f, w = first_difference(p), whole_game(p)
        if f is None:
            A('- **%s 第 %d 局（种子 %d）**：整局命令与 G 相同，但结果不同（G %s，%d 拍；纯神经 %s，%d 拍）。' % (p['process'], p['index'], p['seed'], p['g']['outcome'], p['g']['steps'], p['c']['outcome'], p['c']['steps']))
            continue
        A('- **%s 第 %d 局（种子 %d，%s，阵容 追猎 %d 狂热 %d 巨像 %d）**：G 胜（%d 拍），纯神经 %s（%d 拍）。首次分歧在第 %d 拍，%s。当拍有 %d 个单位与 G 不同：%s。'
          % (p['process'], p['index'], p['seed'], '分散出生' if p['dispersed'] else '集中出生', p['stalkers'], p['zealots'], p['colossus'], p['g']['steps'], p['c']['outcome'], p['c']['steps'],
             f['beat'] + 1, '交战期' if f['contact'] else '集结期', len(f['units']),
             '；'.join('%s u%d：G %s → 纯神经 %s（%s）' % (u['type'], u['unit'], kind(u['g']), kind(u['bc']), u['change']) for u in f['units'])))
        if w['contact_diff'] is not None:
            A('  - 交战期里第一次不听 G 的建议（在纯神经自己的轨迹上）：第 %d 拍（首次接敌是第 %d 拍），%s。'
              % (w['contact_diff'] + 1, w['first_contact'] + 1, '；'.join('%s u%d：G 建议 %s → 纯神经 %s（%s）' % (u['type'], u['unit'], kind(u['g']), kind(u['bc']), u['change']) for u in w['contact_units'])))
        else:
            A('  - 交战期里没有不听 G 建议的拍（在纯神经自己的轨迹上）。')
        A('  - 之后：纯神经整局有 %d 拍与 G 在它自己轨迹上的建议不同（%s）；首次减员在第 %s 拍（G 的那局第 %s 拍）。'
          % (w['diff_beats'], '，'.join('%s %d' % kv for kv in w['counts'].most_common()) or '无', w['first_death'], w['g_first_death']))
    A('')
    text = '\n'.join(out) + '\n'
    Path(md).write_text(text)
    print(text)


if __name__ == '__main__':
    main()
