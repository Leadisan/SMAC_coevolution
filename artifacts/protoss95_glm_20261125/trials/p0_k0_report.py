"""Capability table of P0/K0 against G on the same openings (upper_p0_contract.md, section 7), with the verdicts R1-R6.

  p0_k0_report.py <k0 arm> <first> <last> [--split sh1] [--frozen k_kiteafter] [--md p0_k0_capability.md]
                                    [--pilot] [--replay <prefix>]

Reads recorded games only; nothing is played here. The K0 arm's trace carries G's orders and the contract's per-beat
record under tactic.p0. The control group is taken from the frozen deployment's own games on the same openings with
the same start conditions (the windows that would have triggered), so treatment and control are measured alike.

Conventions. A window opens on beat t0. "Hit within k beats" follows the mechanism probe: the enemy zealot is within
0.4 of its melee reach of one of our stalkers and that stalker loses health between rows t and t+1, first such t - t0 <= k
(k = 2 therefore means the first three beat intervals). The same rule is applied to treatment and control. Swings are
attributed by adjacency because enemy orders are not public.
"""
import collections
import math
import sys
from pathlib import Path

import lib
sys.path.insert(0, str(Path(__file__).resolve().parent.parent / 'skills'))
from p0_intercept import P0InterceptContract, STALKER, VIOLATIONS, ZEALOT, dist, observe_row, reach, start_state

HORIZON = 14
HEAD = ['组', '触发/窗口数', '2 拍内被砍', '1 拍内被砍', '5 拍内被砍', '3 拍内我方追猎者掉血', '敌狂热者 14 拍内掉血', '敌狂热者死亡', '不向追猎者逼近的拍数', '局部达成率']


def p0(row):
    return (row.get('tactic') or {}).get('p0') or {}


# ------------------------------------------------------------------ the K0 games
def triggers(g):
    """Every trigger of one K0 game, rebuilt from the per-beat record."""
    out, cur = [], None
    for t, row in enumerate(g['rows']):
        info = p0(row)
        if not info:
            continue
        assert row['step'] - 1 == t, ('rows are not one per beat', g['split'], g['index'])
        if info.get('on'):
            if info['k'] == 0:
                cur = dict(g=g, index=g['index'], tid=info['tid'], t0=t, a=info['a'], b=info['b'], e=info['e'], s=info['s'],
                           start=info['s0'], beats=[], reach=-1, engage=0, line=0, passed=0, v=[0] * len(VIOLATIONS), end='X6')
                out.append(cur)
            cur['beats'].append(t)
            cur['reach'] = max(cur['reach'], info['r'])
            cur['engage'] = max(cur['engage'], info['en'])
            cur['line'] = max(cur['line'], info['ol'])
            cur['v'], cur['passed'] = info['v'], info.get('ps', 0)
        elif cur is not None and info.get('tid') == cur['tid'] and info.get('rea'):
            cur['end'], cur['v'] = info['rea'], info['v']
            cur = None
    for tr in out:
        tr['dur'] = len(tr['beats'])
    return out


def divergence(tr):
    acts = dict(a=collections.Counter(), b=collections.Counter())
    diff = dict(a=0, b=0)
    for t in tr['beats']:
        row, info = tr['g']['rows'][t], p0(tr['g']['rows'][t])
        for name, unit in (('a', tr['a']), ('b', tr['b'])):
            order, given = row['actions'][unit], info['g'][unit]
            diff[name] += order != given
            acts[name]['attack e' if order == 6 + tr['e'] else 'attack other' if order >= 6 else 'stop' if order == 1 else 'move'] += 1
    return diff, acts


def uncontrolled(g):
    """(unit-orders on which a unit that G should control did not get G's order, unit-orders checked)."""
    bad = beats = 0
    for row in g['rows']:
        info = p0(row)
        if not info:
            continue
        beats += 1
        bound = {info['a'], info['b']} if info.get('on') else set()
        bad += sum(1 for u in range(5) if u not in bound and row['actions'][u] != info['g'][u])
    return bad, beats


def shots(rows, unit, t0, dur):
    n = 0
    for t in range(t0, min(len(rows) - 1, t0 + dur)):
        u, v = rows[t]['allies'].get('u%d' % unit), rows[t + 1]['allies'].get('u%d' % unit)
        if u and v and u[4] is not None and v[4] > max(0., u[4] - 8) + .3:
            n += 1
    return n


# ------------------------------------------------------------------ physical measures, identical for treatment and control
def physics(rows, t0, e, s, a=None, dur=0):
    """What the enemy zealot e did from beat t0 on, measured the same way for treatment and control."""
    R, n = rows, len(rows)
    E, S = 'e%d' % e, 'u%d' % s
    z0, s0 = R[t0]['visible_enemies'][E][1], R[t0]['allies'][S][1]
    line = dist(z0, s0)
    ax = ((s0[0] - z0[0]) / line, (s0[1] - z0[1]) / line) if line > .5 else (1., 0.)
    out = dict(first=None, dmg3=0., dmg_skill=0., e_dmg=0., e_dead=False, e_gone=False, lat=0., stall=0, a_dmg=0.)
    prev = z0
    for t in range(t0, min(n - 1, t0 + HORIZON)):
        now, nxt = R[t], R[t + 1]
        if E not in now['visible_enemies']:
            out['e_gone'] = True
            break
        foe = now['visible_enemies'][E]
        z = foe[1]
        if t > t0:
            out['stall'] += ((z[0] - prev[0]) * ax[0] + (z[1] - prev[1]) * ax[1]) < .3     # not closing in on the stalker
        out['lat'] = max(out['lat'], abs((z[0] - z0[0]) * ax[1] - (z[1] - z0[1]) * ax[0]))
        left = foe[2] + foe[3]
        if E in nxt['visible_enemies']:
            out['e_dmg'] += max(0., left - nxt['visible_enemies'][E][2] - nxt['visible_enemies'][E][3])
        elif left <= 35.:
            out['e_dmg'] += left
            out['e_dead'] = True                     # gone with at most one swing of health left: counted as killed
        for u, x in now['allies'].items():
            if x[0] == STALKER and u in nxt['allies'] and dist(z, x[1]) <= reach(ZEALOT, STALKER) + .4:
                lost = max(0., x[2] + x[3] - nxt['allies'][u][2] - nxt['allies'][u][3])
                if lost >= 1.:
                    if out['first'] is None:
                        out['first'] = t - t0
                    if t - t0 < 3:
                        out['dmg3'] += lost
                    if t - t0 < dur:
                        out['dmg_skill'] += lost
        if a is not None and t - t0 < dur:
            x, y = now['allies'].get('u%d' % a), nxt['allies'].get('u%d' % a)
            if x and y:
                out['a_dmg'] += max(0., x[2] + x[3] - y[2] - y[3])
        prev = z
    return out


# ------------------------------------------------------------------ control windows on the frozen deployment's games
def controls(g):
    """(windows where every start condition holds, windows where only C4 fails because 甲 is already on the line)."""
    c = P0InterceptContract()
    window, online = [], []
    was_q = was_o = False
    for t, row in enumerate(g['rows']):
        view = observe_row(row)
        roles, why = c.qualify(view, row['actions'])
        if roles is not None and not was_q:
            window.append(dict(index=g['index'], t0=t, a=roles['a'], b=roles['b'], e=roles['e'], s=roles['s'], start=start_state(view, roles)))
        if roles is None and why == 'C4' and not was_o:
            r2, _ = c.bind(view)
            if r2 is not None:
                online.append(dict(index=g['index'], t0=t, a=r2['a'], b=r2['b'], e=r2['e'], s=r2['s'], start=start_state(view, r2)))
        was_q, was_o = roles is not None, roles is None and why == 'C4'
        c.remember(view)
    for w in window + online:
        w.update(physics(g['rows'], w['t0'], w['e'], w['s']))
    return window, online


# ------------------------------------------------------------------ helpers
def pct(k, n):
    return 100. * k / n if n else float('nan')


def sign_test(rescued, lost):
    n = rescued + lost
    if not n:
        return 1.
    k = min(rescued, lost)
    return min(1., 2 * sum(math.comb(n, i) for i in range(k + 1)) / 2 ** n)


def scattered_zealots(g):
    return g['roster']['dispersed'] and g['roster']['zealots'] >= 1


def hit(w, k):
    return w['first'] is not None and w['first'] <= k


def load(split, arm, first, last):
    out = []
    for i in range(first, last + 1):
        try:
            out.append(lib.game(split, arm, i))
        except Exception as exc:                     # a missing game is reported, not skipped silently
            print('MISSING %s %s %d: %s' % (split, arm, i, exc), file=sys.stderr)
    return out


def analyse(k0_games, frozen_games, replay=None):
    """Every trigger with its section-7 fields, the control windows, and the frozen games by index."""
    T = []
    for g in k0_games:
        ordinal = 0
        for tr in triggers(g):
            ordinal += 1
            tr['n'] = ordinal
            tr.update(physics(g['rows'], tr['t0'], tr['e'], tr['s'], tr['a'], tr['dur']))
            tr['diff'], tr['acts'] = divergence(tr)
            tr['shots'] = shots(g['rows'], tr['b'], tr['t0'], tr['dur'])
            tr['viol'] = dict(zip(VIOLATIONS, tr['v']))
            tr['success'] = tr['dmg3'] == 0 and tr['line'] >= 1 and sum(tr['v'][:5]) == 0
            tr['e1_excluded'] = tr['dmg3'] == 0 and tr['line'] == 0        # no swing, but 甲 never got between: not a success (E1)
            tr['shots_g'] = None
            if replay:
                try:
                    rep = lib.game(g['split'], replay + str(ordinal), g['index'])
                    same = all(rep['rows'][t]['actions'] == g['rows'][t]['actions'] for t in range(tr['t0']))
                    if same:
                        tr['shots_g'] = shots(rep['rows'], tr['b'], tr['t0'], tr['dur'])
                        tr['rep_outcome'] = rep['outcome']
                except Exception:
                    pass
            tr['redirect'] = sum(1 for t in tr['beats'] if p0(tr['g']['rows'][t])['g'][tr['b']] >= 6 and p0(tr['g']['rows'][t])['g'][tr['b']] != 6 + tr['e'])
            T.append(tr)
    C = []
    for g in frozen_games:
        window, online = controls(g)
        C += [dict(w, kind='control') for w in window] + [dict(w, kind='online') for w in online]
    return T, C, {g['index']: g for g in frozen_games}


def summarise(T, k0_games):
    games = k0_games
    scope = [g for g in games if scattered_zealots(g)]
    with_t = {tr['g']['index'] for tr in T}
    viol = collections.Counter()
    for tr in T:
        viol.update(tr['viol'])
    blocked = collections.Counter()
    for g in games:
        if g['rows']:
            blocked.update(p0(g['rows'][-1]).get('blk', {}))
    bad = sum(uncontrolled(g)[0] for g in games)
    beats = sum(uncontrolled(g)[1] for g in games)
    return dict(games=games, scope=scope, scope_ids={g['index'] for g in scope}, with_t=with_t, viol=viol, blocked=blocked, bad=bad, beats=beats,
                ends=collections.Counter(tr['end'] for tr in T))


# ------------------------------------------------------------------ pilot checks
def pilot(k0_games, frozen_games):
    T, C, frozen = analyse(k0_games, frozen_games)
    S = summarise(T, k0_games)
    in_scope = S['with_t'] & S['scope_ids']
    print('PILOT games %d (scattered with a zealot: %d); triggers %d in %d games; scattered-with-zealot games with a trigger %d of %d (%.0f%%)'
          % (len(k0_games), len(S['scope']), len(T), len(S['with_t']), len(in_scope), len(S['scope']), pct(len(in_scope), len(S['scope']))))
    print('PILOT triggers per game %.2f; active beats per trigger %s' % (len(T) / max(1, len(k0_games)), dict(sorted(collections.Counter(tr['dur'] for tr in T).items()))))
    print('PILOT end reasons %s' % dict(S['ends']))
    print('PILOT X4 (no path) exits %.1f%% of triggers; charger present but no start, by condition %s' % (pct(S['ends'].get('X4', 0), len(T)), dict(S['blocked'])))
    print('PILOT uncontrolled units: %d of %d unit-orders differ from G' % (S['bad'], S['beats']))
    print('PILOT violations E1 E2 E3 E4 E5 mask = %s' % [S['viol'].get(k, 0) for k in VIOLATIONS])
    print('PILOT reached block point: any beat %d, within 2 beats %d, on start beat %d; engaged %d; on line >= 1 beat %d'
          % (sum(tr['reach'] >= 0 for tr in T), sum(0 <= tr['reach'] <= 2 for tr in T), sum(tr['reach'] == 0 for tr in T),
             sum(tr['engage'] for tr in T), sum(tr['line'] >= 1 for tr in T)))
    control = [w for w in C if w['kind'] == 'control']
    print('PILOT hit within 2 beats: treatment %.1f%% (%d), control %.1f%% (%d); within 5: %.1f%% vs %.1f%%; local success %.1f%%'
          % (pct(sum(hit(tr, 2) for tr in T), len(T)), len(T), pct(sum(hit(w, 2) for w in control), len(control)), len(control),
             pct(sum(hit(tr, 5) for tr in T), len(T)), pct(sum(hit(w, 5) for w in control), len(control)), pct(sum(tr['success'] for tr in T), len(T))))
    print('PILOT same-prefix replays available for %d triggers' % sum(tr['shots_g'] is not None for tr in T))
    return T


# ------------------------------------------------------------------ full report
def table(header, rows):
    return ['| ' + ' | '.join(str(x) for x in header) + ' |', '|' + '|'.join('---' for _ in header) + '|'] + \
           ['| ' + ' | '.join(str(x) for x in r) + ' |' for r in rows]


def group(name, W):
    n = len(W)
    done = [w for w in W if 'success' in w]
    return [name, n, '%.1f%%' % pct(sum(hit(w, 2) for w in W), n), '%.1f%%' % pct(sum(hit(w, 1) for w in W), n), '%.1f%%' % pct(sum(hit(w, 5) for w in W), n),
            '%.1f' % (sum(w['dmg3'] for w in W) / max(1, n)), '%.1f' % (sum(w['e_dmg'] for w in W) / max(1, n)),
            '%.1f%%' % pct(sum(w['e_dead'] for w in W), n), '%.1f' % (sum(w['stall'] for w in W) / max(1, n)),
            '%.1f%%' % pct(sum(w['success'] for w in done), len(done)) if done else '—']


def paired_replay(W):
    """(rescued, lost) over triggers: the K0 game against the replay in which G alone decides from the trigger's beat on."""
    W = [tr for tr in W if tr.get('rep_outcome')]
    r = sum(1 for tr in W if tr['rep_outcome'] != 'win' and tr['g']['outcome'] == 'win')
    l = sum(1 for tr in W if tr['rep_outcome'] == 'win' and tr['g']['outcome'] != 'win')
    return len(W), r, l


def paired(ids, games, frozen):
    r = sum(1 for i in ids if i in frozen and frozen[i]['outcome'] != 'win' and games[i]['outcome'] == 'win')
    l = sum(1 for i in ids if i in frozen and frozen[i]['outcome'] == 'win' and games[i]['outcome'] != 'win')
    return r, l


def report(k0_games, frozen_games, split, first, last, arm, replay):
    T, C, frozen = analyse(k0_games, frozen_games, replay)
    S = summarise(T, k0_games)
    games = {g['index']: g for g in k0_games}
    scope_ids, with_t = S['scope_ids'], S['with_t']
    in_scope = with_t & scope_ids
    control = [w for w in C if w['kind'] == 'control']
    online = [w for w in C if w['kind'] == 'online']
    reached = [tr for tr in T if 0 <= tr['reach'] <= 2]
    unreached = [tr for tr in T if not 0 <= tr['reach'] <= 2]
    near_ok = [tr for tr in reached if tr['line'] >= 1]
    control_near = [w for w in control if w['start']['d_ab'] <= 2.3]
    viol, ends, n = S['viol'], S['ends'], len(T)
    rescued, lost = paired(set(games), games, frozen)
    p = sign_test(rescued, lost)
    replays = [tr for tr in T if tr['shots_g'] is not None]
    shots_k0, shots_g = sum(tr['shots'] for tr in replays), sum(tr['shots_g'] for tr in replays)
    low = [tr for tr in replays if tr['shots'] < .8 * tr['shots_g']]
    diff_b = sum(tr['diff']['b'] for tr in T)
    h = lambda W, k: pct(sum(hit(w, k) for w in W), len(W))
    h2t, h2c, h2n, h5t, h5c = h(reached, 2), h(control, 2), h(control_near, 2), h(reached, 5), h(control, 5)
    d_all, d_near = h2c - h2t, h2n - h2t
    ok = sum(tr['success'] for tr in T)
    excluded = sum(tr['e1_excluded'] for tr in T)
    acts = {name: collections.Counter() for name in 'ab'}
    for tr in T:
        for name in 'ab':
            acts[name].update(tr['acts'][name])
    wins_k0 = sum(g['outcome'] == 'win' for i, g in games.items() if i in frozen)
    wins_g = sum(frozen[i]['outcome'] == 'win' for i in games if i in frozen)
    r1 = max(d_all, d_near) >= 10.
    r2a = viol.get('E2', 0) > .05 * max(1, diff_b)
    r2b = bool(replays) and shots_k0 < .8 * shots_g
    r3 = len(in_scope) < .2 * len(S['scope']) or ends.get('X4', 0) > .3 * n
    r6 = lost > rescued and p < .05
    md = []
    A = md.append
    A('# P0/K0 能力表：`%s` 对冻结部署 G，%s 第 %d–%d 局' % (arm, split, first, last))
    A('')
    A('由 `trials/p0_k0_report.py` 从记录下来的对局生成，没有重放任何一局。基线是冻结臂 `k_kiteafter`（`skills/support14.py`）。这是开发验证面板，**不是验收面板**，第 10 节的整局数字不能当作正式成绩。')
    A('')
    A('口径：窗口在第 t0 拍打开。“k 拍内被砍”沿用摸底的算法——敌狂热者进入我方某个追猎者的近战射程外 0.4 以内，且该追猎者在第 t 到 t+1 行之间掉血，首个这样的 t−t0 ≤ k（所以 k=2 指前三个拍间隔）。处理组和对照组用同一条规则。敌方指令不可见，挥刀按邻近关系归因。')
    A('')
    A('## 1. 触发与覆盖')
    A('')
    md += table(['K0 对局数', '分散出生且含狂热者', '总触发数', '有触发的对局', '其中分散含狂热者', '每局触发', '分散含狂热者对局每局触发'],
                [[len(k0_games), len(S['scope']), n, '%d (%.0f%%)' % (len(with_t), pct(len(with_t), len(k0_games))),
                  '%d (%.0f%%)' % (len(in_scope), pct(len(in_scope), len(S['scope']))), '%.2f' % (n / max(1, len(k0_games))), '%.2f' % (n / max(1, len(S['scope'])))]])
    A('')
    md += table(['结束原因', '触发数', '占比'], [[k, v, '%.1f%%' % pct(v, n)] for k, v in sorted(ends.items(), key=lambda kv: -kv[1])])
    A('')
    A('持续拍数分布：' + ('，'.join('%d 拍 %d' % (k, v) for k, v in sorted(collections.Counter(tr['dur'] for tr in T).items())) or '无') + '。')
    A('')
    A('有冲锋的敌狂热者、但后面某条启动条件没通过的拍数：' + ('，'.join('%s %d' % (k, v) for k, v in sorted(S['blocked'].items())) or '无') + '。')
    A('')
    A('## 2. 到达拦截点')
    A('')
    md += table(['任意拍到达（拦截点 0.6 内）', '2 拍内到达', '启动拍即到达', '进入缠斗（T3）', '在线上至少 1 拍'],
                [['%d (%.1f%%)' % (sum(tr['reach'] >= 0 for tr in T), pct(sum(tr['reach'] >= 0 for tr in T), n)),
                  '%d (%.1f%%)' % (len(reached), pct(len(reached), n)), '%d (%.1f%%)' % (sum(tr['reach'] == 0 for tr in T), pct(sum(tr['reach'] == 0 for tr in T), n)),
                  '%d (%.1f%%)' % (sum(tr['engage'] for tr in T), pct(sum(tr['engage'] for tr in T), n)),
                  '%d (%.1f%%)' % (sum(tr['line'] >= 1 for tr in T), pct(sum(tr['line'] >= 1 for tr in T), n))]])
    A('')
    A('## 3. 物理效果与对照组')
    A('')
    md += table(HEAD, [group('处理组：全部触发', T), group('处理组：甲 2 拍内到过拦截点', reached), group('处理组：甲未在 2 拍内到达', unreached),
                       group('对照组：G 对局里满足全部启动条件的窗口', control), group('对照组：其中甲离拦截点 ≤ 2.3', control_near),
                       group('参照：G 对局里甲已在线上的窗口', online)])
    A('')
    A('**R1 的数字：甲 2 拍内到过拦截点的 %d 次触发里，2 拍内被砍 %.1f%%；对照组（G 自己的对局，%d 个窗口）%.1f%%，相差 **%.1f 个百分点**；只看甲离拦截点 ≤ 2.3 的对照窗口（%d 个）是 %.1f%%，相差 %.1f 个百分点。5 拍内：%.1f%% 对 %.1f%%。**'
      % (len(reached), h2t, len(control), h2c, d_all, len(control_near), h2n, d_near, h5t, h5c))
    A('')
    A('## 4. 局部物理达成率')
    A('')
    md += table(['局部达成', '未达成', '其中：没被砍但甲没到过线上（E1 排除，不计成功）', '其中：3 拍内被砍', '其中：有违规'],
                [['%d (%.1f%%)' % (ok, pct(ok, n)), n - ok, excluded, sum(tr['dmg3'] > 0 for tr in T), sum(sum(tr['v'][:5]) > 0 for tr in T)]])
    A('')
    A('达成 = 启动后 3 个拍间隔内敌狂热者没有对我方追猎者造成伤害，且甲在线上（横向偏移 ≤ 1.0 且在两点之间）至少 1 拍，且 E1–E5 无违规。')
    A('')
    A('## 5. 乙的开火（E2）')
    A('')
    if replays:
        md += table(['乙实际开火（有同前缀复演的触发）', '同前缀复演里 G 的开火', '合计比', '低于 G 的 80% 的触发', 'E2 违规拍数', '乙与 G 命令不同的拍数'],
                    [[shots_k0, shots_g, '%.2f' % (shots_k0 / max(1, shots_g)), '%d (%.1f%%)' % (len(low), pct(len(low), len(replays))), viol.get('E2', 0), diff_b]])
        A('')
        A('同前缀复演覆盖 %d of %d 次触发：臂 `%s1`、`%s2`… 逐拍照抄 K0 对局在 t0 之前的命令，之后交给 G；前缀经逐拍核对一致才计入。' % (len(replays), n, replay, replay))
    else:
        A('没有可用的同前缀复演数据。E2 违规拍数 %d；乙与 G 命令不同的拍数 %d。' % (viol.get('E2', 0), diff_b))
    A('')
    A('## 6. 分歧拍数与动作')
    A('')
    md += table(['', '与 G 命令不同的拍数', '攻击 e', '攻击别的敌人', '停', '移动'],
                [['甲（拦截者）', sum(tr['diff']['a'] for tr in T), acts['a']['attack e'], acts['a']['attack other'], acts['a']['stop'], acts['a']['move']],
                 ['乙（支援者）', diff_b, acts['b']['attack e'], acts['b']['attack other'], acts['b']['stop'], acts['b']['move']]])
    A('')
    A('## 7. 违规与掩码')
    A('')
    md += table(['错误', '次数', '要求'],
                [['E1 单纯后退算成功', '—（记账规则）', '%d 个“没被砍但甲没到过线上”的触发已排除，未计成功' % excluded],
                 ['E2 放弃致命一枪', viol.get('E2', 0), '必须为 0'], ['E3 未接敌启动', viol.get('E3', 0), '必须为 0'],
                 ['E4 追击 / 越过敌人', viol.get('E4', 0), '必须为 0'], ['E5 打断挥刀', viol.get('E5', 0), '必须为 0'],
                 ['执行器越出合同允许集', viol.get('mask', 0), '必须为 0']])
    A('')
    A('## 8. 未受控单位')
    A('')
    A('技能未激活时的 5 人、激活时的其余 3 人，合计 %d 个单位·拍，命令与 G 不同的有 **%d** 个。' % (S['beats'], S['bad']))
    A('')
    A('## 9. 分层')
    A('')
    A('每行依次是：触发数、2 拍内被砍、1 拍内被砍、5 拍内被砍、3 拍内我方追猎者掉血、敌狂热者 14 拍内掉血、敌狂热者死亡、不向追猎者逼近的拍数、局部达成率。')
    A('')
    strata = [('按启动时敌我距离 dist(e,s)', [('≤ 2.5', lambda tr: tr['start']['d_es'] <= 2.5), ('2.5–4', lambda tr: 2.5 < tr['start']['d_es'] <= 4), ('> 4', lambda tr: tr['start']['d_es'] > 4)]),
              ('按甲到拦截点的距离 dist(甲,B)', [('≤ 1.2', lambda tr: tr['start']['d_ab'] <= 1.2), ('1.2–2.3', lambda tr: 1.2 < tr['start']['d_ab'] <= 2.3), ('2.3–3.4', lambda tr: tr['start']['d_ab'] > 2.3)]),
              ('按出生方式', [('分散出生', lambda tr: tr['g']['roster']['dispersed']), ('集中出生', lambda tr: not tr['g']['roster']['dispersed'])]),
              ('按我方狂热者数量', [('%d 个' % z, lambda tr, z=z: tr['start']['zealots'] == z) for z in (1, 2, 3)]),
              ('按乙启动时是否就绪', [('就绪', lambda tr: tr['start']['b_ready']), ('未就绪', lambda tr: not tr['start']['b_ready'])])]
    for title, parts in strata:
        A('**' + title + '**')
        A('')
        rows = []
        for label, member in parts:
            ids = {tr['g']['index'] for tr in T if member(tr)}
            r, l = paired(ids, games, frozen)
            rows.append(group(label, [tr for tr in T if member(tr)]) + ['%d / %d (%+d)' % (r, l, r - l)])
        md += table(HEAD + ['对局救回 / 丢胜（净）'], rows)
        A('')
    A('## 9b. 逐次触发的同前缀配对：输局来自哪一类触发')
    A('')
    A('每次触发都有一局对照：t0 之前逐拍相同，从 t0 起只由 G 决策。下表把“从这一拍起，K0 对 G”的整局差别记到触发头上（一局里的后续触发也算在内；每局的第一次触发之前 K0 模块等于 G，所以它的对照局就是 G 的原局）。')
    A('')
    if replays:
        rows = []
        for name, member in (('全部触发', lambda tr: True), ('甲 2 拍内到过拦截点', lambda tr: 0 <= tr['reach'] <= 2), ('甲未在 2 拍内到达', lambda tr: not 0 <= tr['reach'] <= 2),
                             ('dist(e,s) ≤ 2.5', lambda tr: tr['start']['d_es'] <= 2.5), ('dist(e,s) 2.5–4', lambda tr: 2.5 < tr['start']['d_es'] <= 4), ('dist(e,s) > 4', lambda tr: tr['start']['d_es'] > 4),
                             ('dist(甲,B) ≤ 1.2', lambda tr: tr['start']['d_ab'] <= 1.2), ('dist(甲,B) > 1.2', lambda tr: tr['start']['d_ab'] > 1.2),
                             ('持续 1 拍', lambda tr: tr['dur'] == 1), ('持续 2–3 拍', lambda tr: 2 <= tr['dur'] <= 3), ('持续 4–6 拍', lambda tr: tr['dur'] >= 4),
                             ('该局的第一次触发', lambda tr: tr['n'] == 1), ('该局的后续触发', lambda tr: tr['n'] >= 2),
                             ('G 原本让乙打别的敌人（被改打 e）', lambda tr: tr['redirect'] > 0), ('G 原本就让乙打 e 或不攻击', lambda tr: tr['redirect'] == 0)):
            k, r, l = paired_replay([tr for tr in T if member(tr)])
            rows.append([name, k, r, l, '%+d' % (r - l), '%.1f%%' % pct(sum(hit(tr, 2) for tr in T if member(tr)), max(1, sum(member(tr) for tr in T))),
                         '%.1f%%' % pct(sum(tr['success'] for tr in T if member(tr)), max(1, sum(member(tr) for tr in T)))])
        md += table(['触发类别', '有对照的触发', '救回', '丢胜', '净', '2 拍内被砍', '局部达成率'], rows)
        A('')
    else:
        A('没有可用的同前缀复演，无法按触发归因。')
        A('')
    A('乙被改打敌狂热者：技能期间乙共 %d 个活动拍，其中 %d 拍 G 原本的命令是攻击另一个敌人，%d 拍 G 原本不是在攻击。'
      % (sum(tr['dur'] for tr in T), sum(tr['redirect'] for tr in T),
         sum(sum(1 for t in tr['beats'] if p0(tr['g']['rows'][t])['g'][tr['b']] < 6) for tr in T)))
    A('')
    A('敌狂热者越过（或挤过）甲的拍数：%d，出现在 %d 次触发里；这是物理现象，不计违规。' % (sum(tr['passed'] for tr in T), sum(tr['passed'] > 0 for tr in T)))
    A('')
    A('## 10. 整局配对（开发面板，仅作参考）')
    A('')
    md += table(['对局数', 'G 胜', 'P0/K0 胜', '救回', '丢胜', '净', '符号检验 p'],
                [[len(set(games) & set(frozen)), wins_g, wins_k0, rescued, lost, '%+d' % (rescued - lost), '%.3f' % p]])
    A('')
    A('## 11. R1–R6 判定')
    A('')
    r2_text = ('E2 违规 %d 拍（乙分歧拍 %d）；合计开火比 %s；低于 80%% 的触发 %.1f%%' % (viol.get('E2', 0), diff_b, '%.2f' % (shots_k0 / shots_g) if shots_g else '无（G 没开火）', pct(len(low), len(replays)))) if replays \
        else 'E2 违规 %d 拍；开火对比没有同前缀复演数据' % viol.get('E2', 0)
    r2_verdict = ('**未触发**' if not (r2a or r2b) else '**触发，需修订**') if replays else ('E2 违规部分未触发；开火部分**未判定**')
    md += table(['条件', '推翻标准', '本轮数据', '判定'],
                [['R1 物理效果', '甲 2 拍内到过拦截点的触发，2 拍内被砍率比对照组下降不足 10 个百分点',
                  '%.1f%% 对 %.1f%%（全部对照）→ 下降 %.1f 个百分点；对“甲离拦截点 ≤ 2.3”的对照 %.1f%% → 下降 %.1f 个百分点；其中在线上站住过的 %d 次：%.1f%%'
                  % (h2t, h2c, d_all, h2n, d_near, len(near_ok), h(near_ok, 2)), '**成立（因果成立）**' if r1 else '**不成立（物理效果不足，P0 作废）**'],
                 ['R2 代价', 'E2 违规超过乙分歧拍的 5%，或乙开火低于同前缀 G 的 80%', r2_text, r2_verdict],
                 ['R3 触发量', '有触发的分散含狂热者对局少于 20%，或“无可行路线”退出超过触发的 30%',
                  '%.0f%%（%d/%d）；X4 退出 %.1f%%' % (pct(len(in_scope), len(S['scope'])), len(in_scope), len(S['scope']), pct(ends.get('X4', 0), n)),
                  '**未触发**' if not r3 else '**触发，需修订**'],
                 ['R4 整局价值', '在未参与训练的富集与自然面板上与 G 配对，净收益区间含 0 且点估计低于 +1 个百分点',
                  '本轮只跑开发面板：救回 %d、丢胜 %d、净 %+d（p=%.3f）' % (rescued, lost, rescued - lost, p), '**未判定**（不在本轮范围）'],
                 ['R5 子群', '富集面板为正、自然面板为零', '需要全新面板', '**未判定**（不在本轮范围）'],
                 ['R6 停用', '丢胜多于救回且 p < 0.05', '按局配对：救回 %d、丢胜 %d、p=%.3f%s' % (rescued, lost, p, ('；按触发同前缀配对：救回 %d、丢胜 %d、p=%.3f' % (paired_replay(T)[1], paired_replay(T)[2], sign_test(*paired_replay(T)[1:]))) if replays else ''),
                  '**触发，立即停用**' if r6 else '**未触发**']])
    A('')
    A('## 12. 说明与局限')
    A('')
    A('- 对照组是 G 自己对局里的自然窗口：同一批开局、同一套启动条件、没有技能。处理组到达拦截点之后局面就分岔了，所以 2 拍内的比较最干净，5 拍内的比较次之。')
    A('- “2 拍内到过拦截点”的触发天然偏向甲起步就离拦截点近的情形，所以另列了“甲离拦截点 ≤ 2.3”的对照窗口。')
    A('- 挥刀按邻近关系归因：敌狂热者贴着我方追猎者时，该追猎者掉的血都算在它头上，别的敌人同时打到的部分无法从公开信息里分开；处理组和对照组同样处理。')
    A('- 敌狂热者从视野里消失且剩余血盾不超过 35 时记为死亡。')
    A('- 本面板用于开发，整局配对只作参考；R4、R5 需要在未参与开发的面板上另做。')
    A('')
    stats = dict(triggers=n, games=len(k0_games), scope=len(S['scope']), with_scope=len(in_scope), ends=dict(ends), reached=len(reached),
                 reached_any=sum(tr['reach'] >= 0 for tr in T), engage=sum(tr['engage'] for tr in T), h2t=h2t, h2c=h2c, h2n=h2n, h5t=h5t, h5c=h5c,
                 success=ok, e1_excluded=excluded, viol={k: S['viol'].get(k, 0) for k in VIOLATIONS}, bad=S['bad'], beats=S['beats'],
                 rescued=rescued, lost=lost, p=p, shots_k0=shots_k0, shots_g=shots_g, low=len(low), replays=len(replays),
                 control=len(control), control_near=len(control_near), online=len(online), blocked=dict(S['blocked']), diff_b=diff_b,
                 diff_a=sum(tr['diff']['a'] for tr in T), wins_g=wins_g, wins_k0=wins_k0, r1=r1, r2=(r2a or r2b) if replays else None, r3=r3, r6=r6)
    return '\n'.join(md), stats


def main():
    args = sys.argv[1:]
    arm, first, last = args[0], int(args[1]), int(args[2])
    opt = dict(split='sh1', frozen='k_kiteafter', md='p0_k0_capability.md', replay=None)
    for key in ('split', 'frozen', 'md', 'replay'):
        if '--' + key in args:
            opt[key] = args[args.index('--' + key) + 1]
    k0 = load(opt['split'], arm, first, last)
    frozen = load(opt['split'], opt['frozen'], first, last)
    print('loaded %d K0 games and %d frozen games' % (len(k0), len(frozen)))
    if '--pilot' in args:
        pilot(k0, frozen)
        return
    text, S = report(k0, frozen, opt['split'], first, last, arm, opt['replay'])
    open(opt['md'], 'w').write(text + '\n')
    print('wrote', opt['md'])
    for k, v in S.items():
        print('  %s: %s' % (k, v))


if __name__ == '__main__':
    main()
