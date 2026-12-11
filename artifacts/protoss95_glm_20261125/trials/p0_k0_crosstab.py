"""P0/K0 cross tables from recorded games only: no SC2 game is played.

  p0_k0_crosstab.py <k0 arm> <first> <last> [--replay p0replay_] [--md p0_k0_crosstab.md]

Reads the K0 games (sh1, arm p0k0_on) and their same-prefix replays (arms p0replay_<n>): for every trigger one game that
is identical up to the trigger's beat and is then decided by G alone. "Same-prefix rescued / lost" compares the K0 game
with that replay. Table A crosses "甲 reached the block point within 2 beats" with "乙 was made to leave G's target";
table B splits the no-redirection column by the two start distances; table C counts triggers whose supporter 乙 is the
protected stalker s itself. The trigger record and every measure come from p0_k0_report.py (same definitions as the
capability table).
"""
import collections
import sys
from pathlib import Path

import p0_k0_report as R
from p0_intercept import DIRS, STEP, dist, shift

REACHED = lambda tr: 0 <= tr['reach'] <= 2
BROKE = lambda tr: tr['redirect'] > 0


def cell(W):
    n = len(W)
    k, r, l = R.paired_replay(W)
    return [n, '%.1f%%' % R.pct(sum(R.hit(w, 2) for w in W), n), '%.1f%%' % R.pct(sum(w['success'] for w in W), n),
            k, r, l, '%+d' % (r - l), '%.3f' % R.sign_test(r, l)]


HEAD = ['触发数', '2 拍内被砍', '局部达成率', '有同前缀对照', '救回', '丢胜', '净', '符号检验 p']


def order_kind(order, e):
    return 'attack e' if order == 6 + e else 'attack other' if order >= 6 else 'stop' if order == 1 else 'move'


def s_loss(tr, rows):
    """Health and shields the protected stalker s lost from the trigger's beat over as many beats as the skill lasted."""
    unit, total = 'u%d' % tr['s'], 0.
    for t in range(tr['t0'], min(len(rows) - 1, tr['t0'] + tr['dur'])):
        if unit in rows[t]['allies'] and unit in rows[t + 1]['allies']:
            total += max(0., rows[t]['allies'][unit][2] + rows[t]['allies'][unit][3] - rows[t + 1]['allies'][unit][2] - rows[t + 1]['allies'][unit][3])
    return total


def supporter_is_s(T):
    """Triggers with 乙 == s, and what the skill made s do instead of G's order."""
    rows = collections.Counter()
    for tr in T:
        if tr['b'] != tr['s']:
            continue
        for t in tr['beats']:
            row = tr['g']['rows'][t]
            info = R.p0(row)
            ex, g = row['actions'][tr['b']], info['g'][tr['b']]
            kind = order_kind(ex, tr['e'])
            if kind == 'move':
                u, foe = row['allies']['u%d' % tr['b']], row['visible_enemies'].get('e%d' % tr['e'])
                if u and foe:
                    kind = 'step toward e' if dist(shift(u[1], DIRS[ex], STEP[u[0]]), foe[1]) < dist(u[1], foe[1]) else 'step elsewhere'
            rows[(order_kind(g, tr['e']), kind)] += 1
    return rows


def main():
    args = sys.argv[1:]
    arm, first, last = args[0], int(args[1]), int(args[2])
    replay = args[args.index('--replay') + 1] if '--replay' in args else 'p0replay_'
    out = args[args.index('--md') + 1] if '--md' in args else 'p0_k0_crosstab.md'
    k0 = R.load('sh1', arm, first, last)
    T, _, _ = R.analyse(k0, [], replay)
    withrep = [tr for tr in T if tr.get('rep_outcome')]
    md = []
    A = md.append
    A('# P0/K0 交叉剖析（只读已有对局，未新开一局）')
    A('')
    A('数据：`%s` 在 sh1 第 %d–%d 局的 %d 次触发，以及每次触发一局的同前缀复演（臂 `%s1`…）。口径与 `p0_k0_capability.md` 相同：'
      '"到位" = 甲在启动后 2 拍内到过拦截点 0.6 格内；"拆集火" = 技能期间至少有一拍 G 原本让乙攻击另一个敌人、而乙被执行了攻击 e；'
      '"同前缀救回 / 丢胜" = K0 对局对"t0 之前逐拍相同、之后只由 G 决策"的复演局。' % (arm, first, last, len(T), replay))
    A('')
    A('注意："到位"是技能启动之后才发生的事，按它分格不是因果估计；它回答的是"挡住了的那些对局，整局有没有比同前缀的 G 更多赢"。'
      '一局里后面的触发，其前缀里已经含有前面触发的效果，所以各格的净不能简单相加成"去掉这一格后的净"。')
    A('')
    # ------------------------------------------------------------------ table A
    A('## 表 A：2×2 核心归因')
    A('')
    cols = [('乙未拆集火（G 原令打 e 或不攻击）', lambda tr: not BROKE(tr)), ('乙拆集火（G 原令打别的敌人）', BROKE)]
    rows = []
    for rname, rmem in (('甲 2 拍内到过拦截点', REACHED), ('甲未在 2 拍内到位', lambda tr: not REACHED(tr)), ('合计', lambda tr: True)):
        for cname, cmem in cols:
            W = [tr for tr in T if rmem(tr) and cmem(tr)]
            rows.append([rname if cmem is cols[0][1] else '', cname] + cell(W))
    md += R.table(['甲', '乙'] + HEAD, rows)
    A('')
    for rname, rmem in (('甲 2 拍内到过拦截点', REACHED), ('甲未在 2 拍内到位', lambda tr: not REACHED(tr))):
        md += R.table(['合计'] + HEAD, [[rname] + cell([tr for tr in T if rmem(tr)])])
        A('')
    for cname, cmem in cols:
        md += R.table(['合计'] + HEAD, [[cname] + cell([tr for tr in T if cmem(tr)])])
        A('')
    a11 = [tr for tr in T if REACHED(tr) and not BROKE(tr)]
    k11, r11, l11 = R.paired_replay(a11)
    A('**"甲 2 拍内到位 且 乙未拆集火"这一格：%d 次触发，2 拍内被砍 %.1f%%，局部达成率 %.1f%%，同前缀救回 %d、丢胜 %d、净 %+d（p=%.3f）。**'
      % (len(a11), R.pct(sum(R.hit(w, 2) for w in a11), len(a11)), R.pct(sum(w['success'] for w in a11), len(a11)), r11, l11, r11 - l11, R.sign_test(r11, l11)))
    A('')
    # ------------------------------------------------------------------ table B
    A('## 表 B：乙未拆集火子集内，按启动距离细拆')
    A('')
    des = [('dist(e,s) ≤ 2.5', lambda tr: tr['start']['d_es'] <= 2.5), ('2.5 < dist(e,s) ≤ 4', lambda tr: 2.5 < tr['start']['d_es'] <= 4), ('dist(e,s) > 4', lambda tr: tr['start']['d_es'] > 4)]
    dab = [('dist(甲,B) ≤ 1.2', lambda tr: tr['start']['d_ab'] <= 1.2), ('1.2 < dist(甲,B) ≤ 2.3', lambda tr: 1.2 < tr['start']['d_ab'] <= 2.3), ('dist(甲,B) > 2.3', lambda tr: tr['start']['d_ab'] > 2.3)]
    base = [tr for tr in T if not BROKE(tr)]
    A('**B1 只按 dist(e,s)**（乙未拆集火，共 %d 次触发）' % len(base))
    A('')
    md += R.table(HEAD, [[name] + cell([tr for tr in base if m(tr)]) for name, m in des])
    A('')
    A('**B2 按 dist(e,s) × dist(甲,B)**（乙未拆集火）' )
    A('')
    rows = []
    for name, m in des:
        for name2, m2 in dab:
            W = [tr for tr in base if m(tr) and m2(tr)]
            k, r, l = R.paired_replay(W)
            rows.append([name, name2, len(W), '%.1f%%' % R.pct(sum(0 <= tr['reach'] <= 2 for tr in W), len(W)), '%.1f%%' % R.pct(sum(R.hit(tr, 2) for tr in W), len(W)),
                         '%.1f%%' % R.pct(sum(tr['success'] for tr in W), len(W)), r, l, '%+d' % (r - l)])
    md += R.table(['dist(e,s)', 'dist(甲,B)', '触发数', '2 拍内到位率', '2 拍内被砍', '局部达成率', '救回', '丢胜', '净'], rows)
    A('')
    A('**B3 对照：同样的两张表放在"乙拆集火"子集里**' )
    A('')
    broke = [tr for tr in T if BROKE(tr)]
    md += R.table(HEAD, [[name] + cell([tr for tr in broke if m(tr)]) for name, m in des])
    A('')
    # ------------------------------------------------------------------ table C
    A('## 表 C：口径核对——乙就是被保护者 s 的触发')
    A('')
    same = [tr for tr in T if tr['b'] == tr['s']]
    other = [tr for tr in T if tr['b'] != tr['s']]
    def line(name, W):
        r, l = R.paired_replay(W)[1:]
        return [name, len(W), '%.1f%%' % R.pct(len(W), len(T)), r, l, '%+d' % (r - l), '%.3f' % R.sign_test(r, l)]
    md += R.table(['集合', '触发数', '占全部触发', '救回', '丢胜', '净', '符号检验 p'], [line('乙 == s', same), line('乙 != s', other), line('全部', T)])
    A('')
    rows = []
    for name, m in (('乙 == s 且甲 2 拍内到位', lambda tr: tr['b'] == tr['s'] and REACHED(tr)), ('乙 == s 且甲未到位', lambda tr: tr['b'] == tr['s'] and not REACHED(tr)),
                    ('乙 != s 且甲 2 拍内到位', lambda tr: tr['b'] != tr['s'] and REACHED(tr)), ('乙 != s 且甲未到位', lambda tr: tr['b'] != tr['s'] and not REACHED(tr)),
                    ('乙 != s、甲到位、乙未拆集火', lambda tr: tr['b'] != tr['s'] and REACHED(tr) and not BROKE(tr)),
                    ('乙 != s、甲到位、乙未拆集火、dist(e,s) ≤ 4', lambda tr: tr['b'] != tr['s'] and REACHED(tr) and not BROKE(tr) and tr['start']['d_es'] <= 4)):
        W = [tr for tr in T if m(tr)]
        rows.append([name, len(W), R.paired_replay(W)[1], R.paired_replay(W)[2], '%+d' % (R.paired_replay(W)[1] - R.paired_replay(W)[2]), '%.3f' % R.sign_test(*R.paired_replay(W)[1:])])
    md += R.table(['子集', '触发数', '救回', '丢胜', '净', '符号检验 p'], rows)
    A('')
    kinds = supporter_is_s(T)
    total = sum(kinds.values())
    A('乙 == s 的 %d 次触发里，技能给 s 下了 %d 个命令（G 原本想让 s 做的 → 实际让 s 做的）：' % (len(same), total))
    A('')
    names = {'attack e': '攻击 e', 'attack other': '攻击别的敌人', 'stop': '停', 'move': '移动', 'step toward e': '朝 e 迈一步', 'step elsewhere': '朝别的方向移动'}
    md += R.table(['G 原令（对 s）', '技能让 s 执行', '拍数', '占比'], [[names[g], names[k], v, '%.1f%%' % R.pct(v, total)] for (g, k), v in sorted(kinds.items(), key=lambda kv: -kv[1])])
    A('')
    A('E1 写明"本技能不给被保护者 s 下任何命令"。上表中除"攻击 e ← 攻击 e"以外的每一行，都是技能改了 s 的命令。')
    A('')
    # ------------------------------------------------------------------ what the data say about a single-unit intercept
    A('## 表 D：给 P1 用的两张补充表')
    A('')
    untouched = [tr for tr in T if tr['diff']['b'] == 0]
    A('**D1 乙的命令一拍都没被改动的触发（事实上的单兵拦截）**' )
    A('')
    rows = []
    for name, m in (('乙未被改动', lambda tr: tr['diff']['b'] == 0), ('乙未被改动 且 甲 2 拍内到位', lambda tr: tr['diff']['b'] == 0 and REACHED(tr)),
                    ('乙未被改动 且 甲未到位', lambda tr: tr['diff']['b'] == 0 and not REACHED(tr)), ('乙未被改动 且 甲到位 且 乙 != s', lambda tr: tr['diff']['b'] == 0 and REACHED(tr) and tr['b'] != tr['s']),
                    ('乙未被改动 且 甲到位 且 dist(e,s) > 2.5', lambda tr: tr['diff']['b'] == 0 and REACHED(tr) and tr['start']['d_es'] > 2.5),
                    ('乙的命令被改动过', lambda tr: tr['diff']['b'] > 0)):
        W = [tr for tr in T if m(tr)]
        rows.append([name, len(W)] + cell(W)[1:])
    md += R.table(['子集'] + HEAD, rows)
    A('')
    A('**D2 甲的 2 拍内到位率（全部触发，按启动时的两个距离）**' )
    A('')
    rows = []
    for name, m in des + [('合计', lambda tr: True)]:
        row = [name]
        for name2, m2 in dab:
            W = [tr for tr in T if m(tr) and m2(tr)]
            row.append('%d (%.0f%%)' % (len(W), 100 * sum(REACHED(tr) for tr in W) / len(W)) if W else '0')
        rows.append(row)
    md += R.table(['dist(e,s) \\ dist(甲,B)'] + [name for name, _ in dab], rows)
    A('')
    A('括号里是 K0 的到位率。右上格（敌人还远、甲已经近）是提前量拦截最可能成功的区域。')
    A('')
    A('**D3 被保护者 s 在技能期间的掉血：K0 对局对同前缀复演的同一批拍**' )
    A('')
    rows = []
    for name, m in (('乙 == s', lambda tr: tr['b'] == tr['s']), ('乙 != s', lambda tr: tr['b'] != tr['s']), ('乙 == s 且 G 原本让 s 移动', lambda tr: tr['b'] == tr['s'] and any(R.p0(tr['g']['rows'][t])['g'][tr['b']] in (2, 3, 4, 5) for t in tr['beats']))):
        W = [tr for tr in withrep if m(tr)]
        if not W:
            continue
        k0 = [s_loss(tr, tr['g']['rows']) for tr in W]
        rg = [s_loss(tr, R.lib.game('sh1', replay + str(tr['n']), tr['g']['index'])['rows']) for tr in W]
        rows.append([name, len(W), '%.1f' % (sum(k0) / len(W)), '%.1f' % (sum(rg) / len(rg)), '%.1f' % ((sum(k0) - sum(rg)) / len(W)),
                     sum(1 for a, b in zip(k0, rg) if a > b), sum(1 for a, b in zip(k0, rg) if a < b)])
    md += R.table(['子集', '触发数', 's 在 K0 里掉血', 's 在复演里掉血', '差（K0 − G）', 'K0 掉血更多的触发', 'K0 掉血更少的触发'], rows)
    A('')
    Path(out).write_text('\n'.join(md) + '\n')
    print('wrote', out)
    for key, W in (('reached & not broke', a11), ('reached & broke', [tr for tr in T if REACHED(tr) and BROKE(tr)]),
                   ('not reached & not broke', [tr for tr in T if not REACHED(tr) and not BROKE(tr)]), ('not reached & broke', [tr for tr in T if not REACHED(tr) and BROKE(tr)]),
                   ('b == s', same), ('b != s', other)):
        print('  %-26s n=%3d hit2=%5.1f%% success=%5.1f%% %s' % (key, len(W), R.pct(sum(R.hit(tr, 2) for tr in W), len(W)), R.pct(sum(tr['success'] for tr in W), len(W)), R.paired_replay(W)[1:]))
    print('  orders given to s when b == s:', {('G wanted %s -> made %s' % (g, k)): v for (g, k), v in sorted(kinds.items(), key=lambda kv: -kv[1])})


if __name__ == '__main__':
    main()
