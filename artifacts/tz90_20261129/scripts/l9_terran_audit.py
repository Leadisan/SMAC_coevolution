"""Work order #L-9, phase D: the Terran 90% gap of t_v2_conf_nofm (zero retraining).

  l9_terran_audit.py            writes tz90_20261129/l9_terran_medivac_gap_audit.md and .json

Input: the slim per-beat traces reproduced by run_eval.py --trace for the strongest Terran policy
(t_v2:medfix=conflict_only,spreadfix=intercept,fm=off) on t_dev 300 + t_dev2 300 under
runs/<split>/l9_audit_t_v2_conf_nofm/<idx>/{result.json,trace.json.gz}; every outcome is compared game by game with the
historical records under runs/<split>/t_v2_conf_nofm/ (530/600). A trace row is [step, allies, enemies, acts, mode],
with allies {u: [type, position, HP, weapon cooldown]} for the living units and enemies {e: [type, position, HP]} for the
visible ones. Unit types: 48 Marine, 51 Marauder, 54 Medivac (the enemy is Terran too: a mirror match-up).

Cells: compact / spread (opening spread <= 6) x with / without a Medivac in our opening roster. Per game the audit
reads when each unit died and whether the Medivac was the first loss, where the Medivac stood relative to the bio core
(positive = toward the enemy), how much it healed, whether the first unit lost was isolated, who got the first kill of
the fight, how often ready units were moved instead of fired (run_eval's ready_not_fire), and how much enemy HP was left.
A loss gets one of two base descriptions ("one-sided": at least 150 enemy HP left; "close trade": less) plus any number
of flags. Nothing here is an intervention: the tags describe what a loss looks like, not what caused it.
"""
import gzip
import json
import math
import sys
from collections import Counter
from pathlib import Path

import numpy as np

TZ = Path('/home/ubuntu/yunpan/RSI-STAR/artifacts/tz90_20261129')
TAG = 'l9_audit_t_v2_conf_nofm'
HIST = 't_v2_conf_nofm'
MARINE, MARAUDER, MEDIVAC = 48, 51, 54
TYPES = {MARINE: '陆战队员', MARAUDER: '劫掠者', MEDIVAC: '医疗艇'}
CELLS = [('集中·有医疗艇', True, True), ('集中·无医疗艇', True, False), ('分散·有医疗艇', False, True), ('分散·无医疗艇', False, False)]
ONE_SIDED, FORWARD, ISOLATED = 150, 1.0, 3.0
FLAGS = ('医疗艇先死', '医疗艇站位靠前', '首个阵亡者脱节', '敌方先拿到首次击杀')


def wilson(w, n, z=1.959963984540054):
    if n == 0:
        return (0., 0.)
    p = w / n
    denom = 1 + z * z / n
    center = (p + z * z / (2 * n)) / denom
    half = z * math.sqrt((p * (1 - p) + z * z / (4 * n)) / n) / denom
    return (max(0., center - half), min(1., center + half))


def fisher(a, b, c, d):
    n, r1, c1 = a + b + c + d, a + b, a + c
    pmf = lambda k: math.comb(r1, k) * math.comb(n - r1, c1 - k) / math.comb(n, c1)   # noqa: E731
    p0 = pmf(a)
    return min(1., sum(pmf(k) for k in range(max(0, c1 - (n - r1)), min(r1, c1) + 1) if pmf(k) <= p0 * (1 + 1e-9)))


def load(split):
    games = []
    for folder in sorted((TZ / 'runs' / split / TAG).glob('[0-9][0-9][0-9][0-9]')):
        result = json.loads((folder / 'result.json').read_text())
        with gzip.open(folder / 'trace.json.gz', 'rt') as handle:
            rows = json.load(handle)
        games.append((split, result, rows))
    return games


def analyse(split, result, rows):
    roster = result['init_roster']
    has_med = roster.get('Medivac', 0) > 0
    enemy = Counter(int(t) for t, _ in result['enemy_terminal'])
    a, e = result.get('first_ally_death'), result.get('first_enemy_death')
    g = dict(split=split, index=result['index'], outcome=result['outcome'], win=result['outcome'] == 'win',
             cell=('compact' if result['compact'] else 'spread') + ('|med' if has_med else '|nomed'),
             roster=roster, has_med=has_med, enemy_has_med=enemy.get(MEDIVAC, 0) > 0,
             enemy_roster={TYPES.get(t, str(t)): n for t, n in sorted(enemy.items())},
             steps=result['steps'], ally_alive_end=result['ally_alive_end'], enemy_alive_end=result['enemy_alive_end'],
             ally_hp_left=result['ally_hp_left'], enemy_hp_left=result['enemy_hp_left'],
             first_ally_death=a, first_enemy_death=e,
             first_kill='ours' if (e is not None and (a is None or e < a)) else 'theirs' if (a is not None and (e is None or a < e)) else 'same' if e is not None else 'none',
             ready_not_fire=result['ready_not_fire'], med_heal_beats=result['med_heal_beats'],
             med_idle_with_wounded=result['med_idle_with_wounded'], med_hp_healed=result['med_total_hp_healed'])
    start = rows[0][1]
    keys = sorted(start)
    med = next((k for k in keys if start[k][0] == MEDIVAC), None)
    first_death, first_types, med_death = None, [], None
    for t in range(1, len(rows)):
        gone = [k for k in keys if k not in rows[t][1]]
        if gone and first_death is None:
            first_death = t
            first_types = sorted(TYPES.get(start[k][0], str(start[k][0])) for k in gone)
        if med and med in gone and med_death is None:
            med_death = t
    g.update(first_death=first_death, first_death_types=first_types, med_death=med_death, med_survived=bool(med) and med_death is None,
             med_first=bool(med and first_death is not None and med_death == first_death))
    # where the Medivac stood: signed distance from the bio core toward the enemy centroid (positive = in front)
    front, beats = [], 0
    first_drop = None
    for t, (_, allies, enemies, acts, mode) in enumerate(rows):
        bio = {k: v for k, v in allies.items() if v[0] != MEDIVAC}
        if med and med in allies and bio and enemies:
            bc = np.mean([v[1] for v in bio.values()], axis=0)
            ec = np.mean([v[1] for v in enemies.values()], axis=0)
            axis = ec - bc
            if np.linalg.norm(axis) > 1e-6:
                front.append(float(np.dot(np.asarray(allies[med][1]) - bc, axis / np.linalg.norm(axis))))
                beats += 1
        if med and med in allies and first_drop is None and allies[med][2] < 150.0 - 0.5:
            first_drop = t
    g.update(med_forward_mean=float(np.mean(front)) if front else None, med_front_share=float(np.mean(np.asarray(front) > FORWARD)) if front else None,
             med_contact_beats=beats, med_first_drop=first_drop,
             med_drop_to_death=None if med_death is None or first_drop is None else med_death - first_drop)
    # was the first unit lost isolated?
    if first_death:
        before = rows[first_death - 1][1]
        gone = [k for k in keys if k not in rows[first_death][1]]
        nearest = min((math.dist(before[k][1], before[o][1]) for k in gone for o in before if o not in gone), default=None)
        bio = [v for k, v in before.items() if v[0] != MEDIVAC]
        spread = max((math.dist(a_[1], b_[1]) for a_ in bio for b_ in bio), default=0.)
        g.update(first_lost_nearest_ally=None if nearest is None else round(nearest, 2), bio_spread_at_first_death=round(spread, 2),
                 first_lost_hp_before=[before[k][2] for k in gone])
    # death order of the whole game
    order = []
    for t in range(1, len(rows)):
        for k in keys:
            if k not in rows[t][1] and k not in [x for x, _ in order]:
                order.append((k, t))
    g['death_order'] = [(TYPES.get(start[k][0], '?'), t) for k, t in order]
    if med:
        g['med_hp_last'] = [rows[t][1][med][2] for t in range(max(0, (med_death or len(rows)) - 4), med_death or len(rows)) if med in rows[t][1]]
        g['med_cmds'] = dict(Counter('heal' if x >= 6 else 'move' if 2 <= x <= 5 else 'stop' if x == 1 else 'noop' for x in (r[3][int(med[1:])] for r in rows if med in r[1])))
    # description of a loss: one base label plus every flag that holds
    g['base'] = None
    flags = []
    if not g['win']:
        g['base'] = '一边倒（敌方剩余血量 ≥ 150）' if g['enemy_hp_left'] >= ONE_SIDED else '换血差一点（敌方剩余血量 < 150）'
        if g['med_first']:
            flags.append('医疗艇先死')
        if g['med_forward_mean'] is not None and g['med_forward_mean'] > FORWARD:
            flags.append('医疗艇站位靠前')
        if g.get('first_lost_nearest_ally') is not None and g['first_lost_nearest_ally'] > ISOLATED:
            flags.append('首个阵亡者脱节')
        if g['first_kill'] == 'theirs':
            flags.append('敌方先拿到首次击杀')
    g['flags'] = flags
    g['tags'] = ([g['base']] if g['base'] else []) + flags
    return g


def fmt_none(value, text='—'):
    return text if value is None else value


def main():
    games, history = [], []
    problems = []
    for split in ('t_dev', 't_dev2'):
        for s, result, rows in load(split):
            h = json.loads((TZ / 'runs' / split / HIST / ('%04d' % result['index']) / 'result.json').read_text())
            history.append(h['outcome'] == 'win')
            if h['outcome'] != result['outcome']:
                problems.append('%s/%04d: outcome %s vs historical %s' % (split, result['index'], result['outcome'], h['outcome']))
            games.append(analyse(s, result, rows))
    wins = sum(g['win'] for g in games)
    L = ['# 人族 `t_v2_conf_nofm` 的 90% 缺口体检（工单 #L-9 阶段 D，零重训）', '',
         '策略：`t_v2:medfix=conflict_only,spreadfix=intercept,fm=off`，t_dev 300 + t_dev2 300 局。逐拍精简轨迹由 `run_eval.py --trace` 重新采集（20 进程热引擎），**胜负与历史登记逐局一致：新 %d/600，历史 %d/600（%s）**。距 90%% 还差 %d 局。' % (
             wins, sum(history), '全部一致' if not problems else '%d 处不一致' % len(problems), max(0, 540 - wins)), '',
         '对手也是人族（陆战队员 / 劫掠者 / 医疗艇的镜像对位）；面板生成时双方有没有医疗艇是一致的：我方带医疗艇的 %d 局对手也带，不带的 %d 局对手也不带。所以“有医疗艇格”实际是“医疗艇镜像对位”。' % (
             sum(g['has_med'] for g in games), sum(not g['has_med'] for g in games)), '']
    L += ['  PROBLEM: %s' % p for p in problems[:10]]
    out = dict(games=len(games), wins=wins, aligned=not problems, cells={})
    L += ['', '## 1. 四格胜率', '', '| 格 | 局数 | 胜 | 负 | 平/超时 | 胜率（Wilson 95% CI） | 距 90% 还差 |', '|---|---:|---:|---:|---:|---:|---:|']
    for name, compact, med in CELLS:
        gs = [g for g in games if g['cell'] == ('compact' if compact else 'spread') + ('|med' if med else '|nomed')]
        w, n = sum(g['win'] for g in gs), len(gs)
        lo, hi = wilson(w, n)
        L.append('| %s | %d | %d | %d | %d | %.1f%%（%.1f–%.1f） | %d |' % (name, n, w, sum(not g['win'] and g['outcome'] != 'win' for g in gs), sum(g['outcome'] in ('draw', 'timeout') for g in gs), 100 * w / max(1, n), 100 * lo, 100 * hi, max(0, math.ceil(0.9 * n) - w)))
        out['cells'][name] = dict(games=n, wins=w)
    with_med = [g for g in games if g['has_med']]
    L += ['', '带医疗艇的 %d 局合计 %d 胜（%.1f%%），不带的 %d 局合计 %d 胜（%.1f%%）；全部 %d 场非胜局里有 %d 场在带医疗艇的局里。' % (
        len(with_med), sum(g['win'] for g in with_med), 100 * sum(g['win'] for g in with_med) / max(1, len(with_med)),
        len(games) - len(with_med), sum(g['win'] for g in games if not g['has_med']), 100 * sum(g['win'] for g in games if not g['has_med']) / max(1, len(games) - len(with_med)),
        len(games) - wins, sum(not g['win'] for g in with_med)), '']
    losses = [g for g in games if not g['win']]
    # ---------------------------------------------------------------- 2. loss descriptions
    has = lambda gs, name: sum(name in g['tags'] for g in gs)   # noqa: E731
    L += ['## 2. 败局画像（按格；基础描述二选一，其余标记可同时成立）', '',
          '| 格 | 败局 | 一边倒（敌方剩余 ≥150 HP） | 换血差一点（<150 HP） | 医疗艇先死 | 医疗艇站位靠前 | 首个阵亡者脱节 | 敌方先拿到首次击杀 | 医疗艇存活到终局 |',
          '|---|---:|---:|---:|---:|---:|---:|---:|---:|']
    out['tags'] = {}
    for name, compact, med in CELLS:
        gs = [g for g in losses if g['cell'] == ('compact' if compact else 'spread') + ('|med' if med else '|nomed')]
        if not gs:
            continue
        row = dict(losses=len(gs), one_sided=has(gs, '一边倒（敌方剩余血量 ≥ 150）'), close=has(gs, '换血差一点（敌方剩余血量 < 150）'),
                   **{f: has(gs, f) for f in FLAGS}, med_survived=sum(g['med_survived'] for g in gs))
        out['tags'][name] = row
        L.append('| %s | %d | %d | %d | %d | %d | %d | %d | %d |' % (name, row['losses'], row['one_sided'], row['close'], row['医疗艇先死'], row['医疗艇站位靠前'], row['首个阵亡者脱节'], row['敌方先拿到首次击杀'], row['med_survived']))
    L += ['', '标记的阈值：医疗艇站位靠前 = 医疗艇在生化核心朝敌方一侧超过 1 格的拍占比的逐局均值 > 1 格；脱节 = 首个阵亡者阵亡前一拍离最近友军 > 3 格；首次击杀按 `first_ally_death` / `first_enemy_death` 比较。']
    # ---------------------------------------------------------------- 3. weakest cell: wins against losses
    L += ['', '## 3. 最弱格（集中·有医疗艇）：胜局对败局', '', '| 指标（逐局均值，除非写明局数） | 胜局 | 败局 |', '|---|---:|---:|']
    weak = [g for g in games if g['cell'] == 'compact|med']
    ww, ll = [g for g in weak if g['win']], [g for g in weak if not g['win']]
    def mean(gs, key): return float(np.mean([g[key] for g in gs if g.get(key) is not None])) if any(g.get(key) is not None for g in gs) else float('nan')   # noqa: E731
    stats = {}
    for key, title in (('med_forward_mean', '医疗艇相对生化核心的前向距离（正 = 靠近敌方）'), ('med_front_share', '医疗艇站在生化核心前方超过 1 格的拍占比'),
                       ('med_hp_healed', '医疗艇治疗量（HP）'), ('med_heal_beats', '医疗艇下达治疗指令的拍数'), ('med_idle_with_wounded', '有伤员而医疗艇空闲的拍数'),
                       ('ready_not_fire', '就绪且有目标却移动的拍数（越多说明越常放弃开火去拉扯）'),
                       ('first_death', '我方首次减员拍'), ('first_enemy_death', '首次击杀拍'), ('first_ally_death', '（记录值）我方首次阵亡拍'),
                       ('steps', '总拍数'), ('ally_hp_left', '终局我方剩余血量'), ('enemy_hp_left', '终局敌方剩余血量')):
        stats[key] = dict(win=mean(ww, key), loss=mean(ll, key))
        L.append('| %s | %.2f | %.2f |' % (title, stats[key]['win'], stats[key]['loss']))
    counts = dict(med_first=sum(g['med_first'] for g in ww), med_survived=sum(g['med_survived'] for g in ww),
                  first_kill_ours=sum(g['first_kill'] == 'ours' for g in ww), first_kill_theirs=sum(g['first_kill'] == 'theirs' for g in ww))
    counts_l = dict(med_first=sum(g['med_first'] for g in ll), med_survived=sum(g['med_survived'] for g in ll),
                    first_kill_ours=sum(g['first_kill'] == 'ours' for g in ll), first_kill_theirs=sum(g['first_kill'] == 'theirs' for g in ll))
    L.append('| 我方先拿到首次击杀的局数 | %d/%d | %d/%d |' % (counts['first_kill_ours'], len(ww), counts_l['first_kill_ours'], len(ll)))
    L.append('| 敌方先拿到首次击杀的局数 | %d/%d | %d/%d |' % (counts['first_kill_theirs'], len(ww), counts_l['first_kill_theirs'], len(ll)))
    L.append('| 医疗艇存活到终局的局数 | %d/%d | %d/%d |' % (counts['med_survived'], len(ww), counts_l['med_survived'], len(ll)))
    L.append('| 医疗艇是第一个阵亡者的局数 | %d/%d | %d/%d |' % (counts['med_first'], len(ww), counts_l['med_first'], len(ll)))
    p_kill = fisher(counts_l['first_kill_ours'], len(ll) - counts_l['first_kill_ours'], counts['first_kill_ours'], len(ww) - counts['first_kill_ours'])
    L += ['', '最弱格 %d 场败局里，医疗艇先死 %d 场、存活到终局 %d 场；敌方先拿到首次击杀 %d 场（胜局里只有 %d/%d 场，Fisher p = %.2e）。败局敌方剩余血量中位数 %.0f，胜局 %.0f。' % (
        len(ll), counts_l['med_first'], counts_l['med_survived'], counts_l['first_kill_theirs'], counts['first_kill_theirs'], len(ww), p_kill,
        float(np.median([g['enemy_hp_left'] for g in ll])), float(np.median([g['enemy_hp_left'] for g in ww]))), '']
    out['weak'] = dict(win=len(ww), loss=len(ll), stats=stats, counts_win=counts, counts_loss=counts_l, first_kill_fisher_p=p_kill,
                       first_death_types_win=dict(Counter('+'.join(g['first_death_types']) or '无' for g in ww)), first_death_types_loss=dict(Counter('+'.join(g['first_death_types']) or '无' for g in ll)))
    L += ['首个阵亡者类型：胜局 %s；败局 %s。' % ('，'.join('%s %d' % kv for kv in Counter('+'.join(g['first_death_types']) or '无' for g in ww).most_common()),
                                                 '，'.join('%s %d' % kv for kv in Counter('+'.join(g['first_death_types']) or '无' for g in ll).most_common())), '']
    # ---------------------------------------------------------------- 4. weakest-cell loss timelines
    L += ['## 4. 最弱格的败局时间线（全部列出）', '',
          '| 局 | 阵亡顺序（单位@拍） | 医疗艇：死亡拍 / 首次掉血拍 / 前向距离均值 / 治疗量 | 首次击杀归属 | 首个阵亡者离最近友军 / 当时生化 spread | 敌方剩余血量 | 就绪却移动的拍数 | 标签 |',
          '|---|---|---|---|---|---:|---|---|']
    out['weak_losses'] = []
    for g in sorted(ll, key=lambda g: (g['split'], g['index'])):
        order = '，'.join('%s@%d' % (t, b) for t, b in g['death_order'])
        if not g['has_med']:
            med = '—（无医疗艇）'
        else:
            med = '%s / %s / %s / %.0f' % ('存活到终局' if g['med_death'] is None else '第 %d 拍阵亡' % g['med_death'], fmt_none(g['med_first_drop']),
                                          ('%.2f' % g['med_forward_mean']) if g['med_forward_mean'] is not None else '—', g['med_hp_healed'])
        L.append('| %s/%04d | %s | %s | %s | %s / %s | %.0f | %d | %s |' % (g['split'], g['index'], order or '无', med, g['first_kill'],
                 fmt_none(g.get('first_lost_nearest_ally')), fmt_none(g.get('bio_spread_at_first_death')), g['enemy_hp_left'], g['ready_not_fire'], '；'.join(g['tags'])))
        out['weak_losses'].append(dict(split=g['split'], index=g['index'], tags=g['tags'], death_order=g['death_order'], first_kill=g['first_kill'],
                                      med_death=g['med_death'], med_survived=g['med_survived'], med_first=g['med_first'], med_drop_to_death=g['med_drop_to_death'],
                                      med_forward_mean=g['med_forward_mean'], med_hp_healed=g['med_hp_healed'], first_lost_nearest_ally=g.get('first_lost_nearest_ally'),
                                      bio_spread_at_first_death=g.get('bio_spread_at_first_death'), enemy_hp_left=g['enemy_hp_left'], ready_not_fire=g['ready_not_fire'],
                                      ally_roster=g['roster'], enemy_roster=g['enemy_roster']))
    # ---------------------------------------------------------------- 5. the other three cells
    L += ['', '## 5. 其余三格的败局（按格汇总）', '', '| 格 | 败局 | 首个阵亡者类型分布 | 敌方先拿到首次击杀 | 首个阵亡者脱节 | 敌方剩余血量中位数 |', '|---|---:|---|---:|---:|---:|']
    out['other'] = {}
    for name, compact, med in CELLS[1:]:
        gs = [g for g in losses if g['cell'] == ('compact' if compact else 'spread') + ('|med' if med else '|nomed')]
        if not gs:
            continue
        first = Counter('+'.join(g['first_death_types']) or '无' for g in gs)
        out['other'][name] = dict(losses=len(gs), first_kill_theirs=sum(g['first_kill'] == 'theirs' for g in gs), isolated=has(gs, '首个阵亡者脱节'),
                                  one_sided=has(gs, '一边倒（敌方剩余血量 ≥ 150）'), enemy_hp_left_median=float(np.median([g['enemy_hp_left'] for g in gs])), first_death_types=dict(first))
        L.append('| %s | %d | %s | %d | %d | %.0f |' % (name, len(gs), '，'.join('%s %d' % kv for kv in first.most_common()), out['other'][name]['first_kill_theirs'], out['other'][name]['isolated'], out['other'][name]['enemy_hp_left_median']))
    L.append('')
    (TZ / 'l9_terran_medivac_gap_audit.json').write_text(json.dumps(dict(summary=out, games=games), indent=1, ensure_ascii=False) + '\n')
    (TZ / 'l9_terran_medivac_gap_audit.md').write_text('\n'.join(L) + '\n')
    print('\n'.join(L))
    return 0 if not problems else 1


if __name__ == '__main__':
    sys.exit(main())
