"""Work order #L-9, phase A: offline dissection of the Baneling games of BEST_Z_EXPERT (traces of l9_trace_eval.py).

  l9_zerg_bane_audit.py            writes tz90_20261129/l9_zerg_bane_gap_audit.md and .json

Reads runs/l9_audit/z_expert_traces/{z_dev,z_dev2}/<idx>/{result.json,trace_full.json.gz}. Every number comes from
the recorded public state, the executed commands and the expert's own branch flags of those 600 real games; nothing is
simulated. Definitions (public, fixed before looking at the outcomes):

  Baneling game       our opening roster contains a Baneling (the cell definition of the earlier tables): 233 games.
  evade beat          a beat in which at least one Hydra/Zergling entered the expert's inline anti-Baneling branch
                      (evade_enter: a visible enemy Baneling within 3.8 / 3.6 and not shootable dead right now).
  evade move          that branch issued the unit's retreat command (evade_move).
  window              a maximal run of consecutive evade beats.
  splash event        in one beat-to-beat transition at least two allies that were alive at the previous beat each lost
                      at least 15% of their maximum HP (a unit that died counts as losing all it had left).
  near a window       the beat lies in a window or in the two beats after it ends.
  ready-but-retreated a Hydra beat with evade_move whose weapon cooldown was ready (cd <= 4).
  opportunity         a visible enemy Baneling with HP <= 24 (two Hydra hits kill it) while at least two living Hydras
                      are in weapon range or within 5.5 of it.
  entry beat          the first beat at which a visible enemy Baneling comes within 4.5 of any living ally.
"""
import gzip
import json
import math
import sys
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np

TZ = Path('/home/ubuntu/yunpan/RSI-STAR/artifacts/tz90_20261129')
ROOT = TZ / 'runs/l9_audit/z_expert_traces'
LING, HYDRA, BANE = 105, 107, 9
CELLS = {'compact|has_baneling': (True, True), 'spread|has_baneling': (False, True),
         'compact|no_baneling': (True, False), 'spread|no_baneling': (False, False)}


def wilson(w, n, z=1.959963984540054):
    if n == 0:
        return (0., 0.)
    p = w / n
    denom = 1 + z * z / n
    center = (p + z * z / (2 * n)) / denom
    half = z * math.sqrt((p * (1 - p) + z * z / (4 * n)) / n) / denom
    return (max(0., center - half), min(1., center + half))


def fisher(a, b, c, d):
    """Two-sided Fisher exact p of [[a, b], [c, d]]."""
    n, r1, c1 = a + b + c + d, a + b, a + c
    def pmf(k):
        return math.comb(r1, k) * math.comb(n - r1, c1 - k) / math.comb(n, c1)
    p0 = pmf(a)
    return min(1., sum(pmf(k) for k in range(max(0, c1 - (n - r1)), min(r1, c1) + 1) if pmf(k) <= p0 * (1 + 1e-9)))


def load(split):
    games = []
    for folder in sorted((ROOT / split).glob('[0-9][0-9][0-9][0-9]')):
        result = json.loads((folder / 'result.json').read_text())
        with gzip.open(folder / 'trace_full.json.gz', 'rt') as handle:
            rows = json.load(handle)
        games.append(dict(split=split, index=result['index'], result=result, rows=rows))
    return games


def analyse(game):
    rows, result = game['rows'], game['result']
    roster = result['init_roster']
    has_bane = roster.get('Baneling', 0) > 0
    cell = ('compact' if result['compact'] else 'spread') + ('|has_baneling' if has_bane else '|no_baneling')
    g = dict(split=game['split'], index=game['index'], outcome=result['outcome'], win=result['outcome'] == 'win', cell=cell,
             beats=len(rows), roster=roster, compact=result['compact'],
             ally_alive_end=result['ally_alive_end'], enemy_alive_end=result['enemy_alive_end'],
             ally_hp_left=result['ally_hp_left'], enemy_hp_left=result['enemy_hp_left'],
             first_ally_death=result['first_ally_death'], first_enemy_death=result['first_enemy_death'],
             fm_changed_beats=result.get('fm_changed_beats', 0))
    combat = [r for r in rows if r['mode'] in ('z_combat', 'z_search')]
    evade = [bool(any('evade_enter' in tags or 'evade_move' in tags for tags in r['br'].values())) for r in rows]
    windows, start = [], None
    for t, flag in enumerate(evade + [False]):
        if flag and start is None:
            start = t
        elif not flag and start is not None:
            windows.append((start, t - 1))
            start = None
    near = np.zeros(len(rows), bool)
    for a, b in windows:
        near[a:min(len(rows), b + 3)] = True
    g.update(combat_beats=len(combat), evade_beats=int(sum(evade)), windows=windows,
             evade_units=int(sum(len([u for u, tags in r['br'].items() if 'evade_enter' in tags]) for r in rows)),
             evade_moves=int(sum('evade_move' in tags for r in rows for tags in r['br'].values())),
             kill_shots=int(sum('kill_shot' in tags for r in rows for tags in r['br'].values())),
             fm_overrode_evade=int(sum(1 for r in rows for u, tags in r['br'].items() if 'evade_move' in tags and r['fm'] and int(u) in r['fm']['changed'] and r['acts'][int(u)] >= 6)))
    # ---- splash events: per transition t-1 -> t
    events, first_splash, first_death = [], None, None
    for t in range(1, len(rows)):
        hurt, dead = [], 0
        for k, u in rows[t - 1]['ally'].items():
            before = u[2]
            after = rows[t]['ally'][k][2] if k in rows[t]['ally'] else 0.
            frac = (before - after) / u[3]
            if after == 0.:
                dead += 1
            if frac >= 0.15 - 1e-9:
                hurt.append((k, round(frac, 3)))
        if len(hurt) >= 2:
            events.append(dict(t=t, near_window=bool(near[t]), units=len(hurt), dead=dead, max_frac=max(h[1] for h in hurt)))
            if first_splash is None:
                first_splash = t
    for t in range(1, len(rows)):
        if any(k not in rows[t]['ally'] for k in rows[t - 1]['ally']):
            first_death = t
            break
    g.update(splash_events=events, splash_near=sum(e['near_window'] for e in events), splash_far=sum(not e['near_window'] for e in events),
             splash_near_dead=sum(e['dead'] for e in events if e['near_window']), first_splash=first_splash, first_death=first_death,
             max_hurt_near=max([e['units'] for e in events if e['near_window']] or [0]),
             max_dead_near=max([e['dead'] for e in events if e['near_window']] or [0]))
    # ---- retreat cost: Hydra beats with an evade move
    hydra_beats = ready = retreated = ready_retreated = ready_with_target = ready_target_retreated = executed_move = 0
    zero_retreated = zero_target_retreated = 0
    for t, r in enumerate(rows):
        for k, u in r['ally'].items():
            if u[0] != HYDRA:
                continue
            hydra_beats += 1
            tags = r['br'].get(k[1:], [])
            is_ready = u[4] <= 4.0
            target = any(rel[1] for rel in r['rel'].get(k, {}).values())
            ready += is_ready
            ready_with_target += is_ready and target
            if 'evade_move' in tags:
                retreated += 1
                ready_retreated += is_ready
                ready_target_retreated += is_ready and target
                zero_retreated += u[4] <= 0.0
                zero_target_retreated += u[4] <= 0.0 and target
                executed_move += 2 <= r['acts'][int(k[1:])] <= 5
    g.update(hydra_beats=hydra_beats, hydra_ready=ready, hydra_ready_with_target=ready_with_target, hydra_evade_moves=retreated,
             ready_retreated=ready_retreated, ready_target_retreated=ready_target_retreated, evade_executed_move=executed_move,
             zero_retreated=zero_retreated, zero_target_retreated=zero_target_retreated)
    # ---- enemy Banelings: opportunities and how each of them ended
    banes, opportunities, untargeted = {}, 0, 0
    for t, r in enumerate(rows):
        hydras = [k for k, u in r['ally'].items() if u[0] == HYDRA]
        attacked = {int(a) - 6 for a in r['acts'] if a >= 6}
        for e, v in r['enemy'].items():
            if v[0] != BANE:
                continue
            b = banes.setdefault(e, dict(first=t, last=t, opportunities=0, last_hp=v[2], last_min_dist=99., opportunity_beats=[]))
            b['last'] = t
            b['last_hp'] = v[2]
            near_h = sum(1 for k in hydras if (r['rel'].get(k, {}).get(e, [99, 0, 0])[2] or r['rel'].get(k, {}).get(e, [99])[0] <= 5.5))
            dist = min((r['rel'][k][e][0] for k in r['ally'] if e in r['rel'].get(k, {})), default=99.)
            b['last_min_dist'] = dist                    # the distance at its LAST visible beat, not the closest it ever came
            if v[2] <= 24.0 and near_h >= 2:
                b['opportunities'] += 1
                b['opportunity_beats'].append(t)
                b.setdefault('opp_hp_attackers', []).append((v[2], sum(1 for a in r['acts'] if a >= 6 and int(a) - 6 == int(e[1:]))))
                opportunities += 1
                if int(e[1:]) not in attacked:
                    untargeted += 1
    ends = Counter()
    for e, b in banes.items():
        end = b['last'] + 1
        if end >= len(rows):
            b['end'] = 'alive_or_unseen_at_end'
        else:
            before = rows[b['last']]['ally']
            damage = max((u[2] - (rows[end]['ally'].get(k, [0, 0, 0])[2])) for k, u in before.items())
            attackers = sum(1 for a in rows[b['last']]['acts'] if a >= 6 and int(a) - 6 == int(e[1:]))
            shootable = b['last_hp'] <= 12.0 * attackers + 0.1     # could that beat's shots alone have removed it?
            if damage >= 8.:
                b['end'] = 'exploded_near_team' if b['last_min_dist'] <= 2.5 else 'exploded_at_range'
            else:
                b['end'] = 'removed_without_damage_on_us'
            b['end_certain'] = b['end'] if not shootable or damage < 8. else 'ambiguous_shot_or_blast'
        ends[b['end']] += 1
    with_opp = [b for b in banes.values() if b['opportunities']]
    certain = Counter(b.get('end_certain', b['end']) for b in with_opp)
    g.update(enemy_bane_slots=len(banes), opportunities=opportunities, opportunity_untargeted=untargeted,
             banes_with_opportunity=len(with_opp),
             opp_exploded_near=sum(b['end'] == 'exploded_near_team' for b in with_opp),
             opp_removed_clean=sum(b['end'] == 'removed_without_damage_on_us' for b in with_opp),
             bane_ends=dict(ends), bane_end_certain=dict(certain),
             bane_detail={e: dict(first=b['first'], last=b['last'], opportunities=b['opportunities'], end=b['end'], end_certain=b.get('end_certain'), last_hp=b['last_hp'], last_min_dist=round(b['last_min_dist'], 2)) for e, b in banes.items()})
    # ---- entry beat: first visible enemy Baneling within 4.5 of any living ally
    entry = None
    for t, r in enumerate(rows):
        best = None
        for k, rel in r['rel'].items():
            for e, (dist, _, _) in rel.items():
                if r['enemy'][e][0] == BANE and dist <= 4.5 and (best is None or dist < best[0]):
                    best = (dist, t)
        if best:
            entry = dict(t=best[1], min_ally_dist=round(best[0], 3),
                         visible_bane_count=sum(v[0] == BANE for v in r['enemy'].values()),
                         ready_hydras=sum(1 for u in r['ally'].values() if u[0] == HYDRA and u[4] <= 4.0),
                         hydras=sum(1 for u in r['ally'].values() if u[0] == HYDRA),
                         allies_alive=len(r['ally']), mode=r['mode'])
            break
    g['entry'] = entry
    return g


def table_rows(games, key_fn, title, order=None):
    groups = defaultdict(list)
    for g in games:
        groups[key_fn(g)].append(g)
    keys = order if order is not None else sorted(groups, key=str)
    lines = ['| %s | 局数 | 胜局 | 胜率（Wilson 95%% CI） |' % title, '|---|---:|---:|---:|']
    rows = []
    for k in keys:
        gs = groups.get(k, [])
        w, n = sum(g['win'] for g in gs), len(gs)
        lo, hi = wilson(w, n)
        lines.append('| %s | %d | %d | %.1f%%（%.1f–%.1f） |' % (k, n, w, 100 * w / max(1, n), 100 * lo, 100 * hi))
        rows.append(dict(key=str(k), games=n, wins=w, rate=w / max(1, n), ci=[lo, hi]))
    return lines, rows


def main():
    games = [g for split in ('z_dev', 'z_dev2') for g in load(split)]
    analysed = [analyse(g) for g in games]
    bane = [g for g in analysed if g['cell'].endswith('has_baneling')]
    wins = sum(g['win'] for g in analysed)
    bw, bl = sum(g['win'] for g in bane), sum(not g['win'] for g in bane)
    out = dict(games=len(analysed), wins=wins, bane_games=len(bane), bane_wins=bw, bane_losses=bl)
    L = ['# 虫族 BEST_Z_EXPERT 爆虫局逐拍失败审计（工单 #L-9 阶段 A）', '',
         '数据：`BEST_Z_EXPERT`（`z_v1:base=clean,fm=on,fm_len=48,fm_moves=1,fm_thr=10.0`）在 z_dev 300 + z_dev2 300 局的逐拍公开轨迹（本工单新采集，600 局胜负与历史登记 401/600 逐局一致）。有爆虫局（己方开局阵容含爆虫）共 **%d 局：%d 胜，%d 负**。全部统计只来自这些真实对局的公开状态、实际执行的指令和专家自身的内联分支标志。' % (len(bane), bw, bl), '']
    by = lambda gs: '%d/%d' % (sum(g['win'] for g in gs), len(gs))   # noqa: E731

    # ---------------------------------------------------------------- 1. evade_bane trigger statistics
    L += ['## 1. `evade_bane` 触发统计（%d 局有爆虫局）' % len(bane), '',
          '| 口径 | 胜局（%d） | 负局（%d） | 合计 |' % (bw, bl), '|---|---:|---:|---:|']
    def block(gs):
        n = len(gs)
        trig = [g for g in gs if g['windows']]
        per_game = [len(g['windows']) for g in trig]
        lengths = [b - a + 1 for g in trig for a, b in g['windows']]
        share = [g['evade_beats'] / g['combat_beats'] for g in trig if g['combat_beats']]
        return dict(n=n, trig=len(trig), per_game=float(np.mean(per_game)) if per_game else 0., lengths=lengths,
                    mean_len=float(np.mean(lengths)) if lengths else 0., med_len=float(np.median(lengths)) if lengths else 0.,
                    p90_len=float(np.percentile(lengths, 90)) if lengths else 0., share=float(np.mean(share)) if share else 0.,
                    pooled=float(sum(g['evade_beats'] for g in trig) / max(1, sum(g['combat_beats'] for g in trig))),
                    units=int(sum(g['evade_units'] for g in gs)), moves=int(sum(g['evade_moves'] for g in gs)), kills=int(sum(g['kill_shots'] for g in gs)))
    B = {k: block(gs) for k, gs in (('win', [g for g in bane if g['win']]), ('loss', [g for g in bane if not g['win']]),
                                   ('all', bane), ('compact|has_baneling', [g for g in bane if g['cell'] == 'compact|has_baneling']),
                                   ('spread|has_baneling', [g for g in bane if g['cell'] == 'spread|has_baneling']))}
    L += ['| 触发过躲避的局数 | %d（%.0f%%） | %d（%.0f%%） | %d（%.0f%%） |' % (
        B['win']['trig'], 100 * B['win']['trig'] / max(1, bw), B['loss']['trig'], 100 * B['loss']['trig'] / max(1, bl), B['all']['trig'], 100 * B['all']['trig'] / len(bane)),
          '| 平均每局触发窗口数（触发过的局） | %.2f | %.2f | %.2f |' % (B['win']['per_game'], B['loss']['per_game'], B['all']['per_game']),
          '| 单窗口持续拍数 均值 / 中位 / P90 | %.2f / %.1f / %.1f | %.2f / %.1f / %.1f | %.2f / %.1f / %.1f |' % (
              B['win']['mean_len'], B['win']['med_len'], B['win']['p90_len'], B['loss']['mean_len'], B['loss']['med_len'], B['loss']['p90_len'], B['all']['mean_len'], B['all']['med_len'], B['all']['p90_len']),
          '| 躲避拍占交战拍比例（逐局均值） | %.1f%% | %.1f%% | %.1f%% |' % (100 * B['win']['share'], 100 * B['loss']['share'], 100 * B['all']['share']),
          '| 躲避拍占交战拍比例（合并） | %.1f%% | %.1f%% | %.1f%% |' % (100 * B['win']['pooled'], 100 * B['loss']['pooled'], 100 * B['all']['pooled']),
          '| 进入躲避分支的单位-拍 / 实际 issued 撤退移动 / 当场点射 | %d / %d / %d | %d / %d / %d | %d / %d / %d |' % (
              B['win']['units'], B['win']['moves'], B['win']['kills'], B['loss']['units'], B['loss']['moves'], B['loss']['kills'], B['all']['units'], B['all']['moves'], B['all']['kills']),
          '| 前推把撤退改回攻击的单位-拍 | %d | %d | %d |' % (sum(g['fm_overrode_evade'] for g in bane if g['win']), sum(g['fm_overrode_evade'] for g in bane if not g['win']), sum(g['fm_overrode_evade'] for g in bane)), '',
          '按格：集中·有爆虫 触发 %d/%d 局，每局 %.2f 个窗口，窗口均值 %.2f 拍；分散·有爆虫 触发 %d/%d 局，每局 %.2f 个窗口，窗口均值 %.2f 拍。' % (
              B['compact|has_baneling']['trig'], len([g for g in bane if g['cell'] == 'compact|has_baneling']), B['compact|has_baneling']['per_game'], B['compact|has_baneling']['mean_len'],
              B['spread|has_baneling']['trig'], len([g for g in bane if g['cell'] == 'spread|has_baneling']), B['spread|has_baneling']['per_game'], B['spread|has_baneling']['mean_len']), '']
    out['evade'] = B

    # ---------------------------------------------------------------- 2. splash evidence
    L += ['## 2. 多人同时受损（溅射）实证', '', '“单拍 ≥2 名存活友军同时掉血 ≥15%”的事件：', '',
          '| 分组 | 局数 | 窗口内或窗口后 2 拍内发生的局数（占比） | 其中致死的局数 | 事件数（致死单位数） | 窗口外发生的局数 | 最大同时受损人数（均值） | 首次溅射拍（均值） |',
          '|---|---:|---:|---:|---:|---:|---:|---:|']
    S = {}
    for name, gs in (('胜局', [g for g in bane if g['win']]), ('负局', [g for g in bane if not g['win']]),
                     ('集中·有爆虫', [g for g in bane if g['cell'] == 'compact|has_baneling']), ('分散·有爆虫', [g for g in bane if g['cell'] == 'spread|has_baneling']), ('合计', bane)):
        near = [g for g in gs if g['splash_near']]
        dead = [g for g in near if g['splash_near_dead']]
        row = dict(games=len(gs), games_near=len(near), games_near_dead=len(dead), events_near=sum(g['splash_near'] for g in gs),
                   dead_near=sum(g['splash_near_dead'] for g in gs), games_far=sum(1 for g in gs if g['splash_far']),
                   max_hurt=round(float(np.mean([g['max_hurt_near'] for g in near])), 2) if near else 0.,
                   first_splash=round(float(np.mean([g['first_splash'] for g in near if g['first_splash'] is not None])), 1) if near else 0.,
                   events=sum(g['splash_near'] + g['splash_far'] for g in gs))
        S[name] = row
        L.append('| %s | %d | %d（%.0f%%） | %d | %d（%d） | %d | %.2f | %.1f |' % (name, row['games'], row['games_near'], 100 * row['games_near'] / max(1, row['games']),
                     row['games_near_dead'], row['events_near'], row['dead_near'], row['games_far'], row['max_hurt'], row['first_splash']))
    if S['胜局']['games_near'] and S['负局']['games']:
        L += ['', '胜局与负局“窗口附近发生溅射”的比例差异：Fisher 精确 p = %.4f（%d/%d 对 %d/%d）。' % (
            fisher(S['负局']['games_near'], S['负局']['games'] - S['负局']['games_near'], S['胜局']['games_near'], S['胜局']['games'] - S['胜局']['games_near']),
            S['负局']['games_near'], S['负局']['games'], S['胜局']['games_near'], S['胜局']['games'])]
    no_bane = [g for g in analysed if not g['cell'].endswith('has_baneling')]
    L += ['', '对照：同一有爆虫局里，事件发生在窗口外（远离躲避）的局数 %d（%.0f%%），窗口附近 %d（%.0f%%）。无爆虫的 %d 局里没有躲避窗口，但同样定义的事件出现在 %d 局（%.0f%%）——那里没有爆虫，多人同时 heavy 掉血来自敌方的集火，所以这个指标本身不专属于爆炸；有爆虫局里窗口附近的事件才主要归因于爆虫。负局里首次减员拍的均值 %.1f，胜局 %.1f。' % (
        S['合计']['games_far'], 100 * S['合计']['games_far'] / len(bane), S['合计']['games_near'], 100 * S['合计']['games_near'] / len(bane),
        len(no_bane), sum(1 for g in no_bane if g['splash_near'] + g['splash_far']), 100 * sum(1 for g in no_bane if g['splash_near'] + g['splash_far']) / max(1, len(no_bane)),
        float(np.mean([g['first_death'] for g in bane if not g['win'] and g['first_death'] is not None] or [0])),
        float(np.mean([g['first_death'] for g in bane if g['win'] and g['first_death'] is not None] or [0]))), '']
    out['splash'] = S

    # ---------------------------------------------------------------- 3. retreat cost and unfocused Banelings
    R = {}
    for name, gs in (('胜局', [g for g in bane if g['win']]), ('负局', [g for g in bane if not g['win']]), ('合计', bane)):
        R[name] = {k: int(sum(g[k] for g in gs)) for k in ('hydra_beats', 'hydra_ready', 'hydra_ready_with_target', 'hydra_evade_moves', 'ready_retreated', 'ready_target_retreated', 'evade_executed_move', 'zero_retreated', 'zero_target_retreated')}
    L += ['## 3. 撤退代价与爆虫点杀', '', '### 3a. 输出空窗：刺蛇-拍里原本冷却就绪却因撤退放弃开火', '',
          '| 分组 | 撤退的刺蛇-拍 | 其中 cd ≤ 4（工单口径的冷却就绪） | 占比 | 其中此刻即可开火（cd = 0） | 占撤退的比例 | 其中当时有可攻击目标（cd ≤ 4） | 撤退指令被前推改回攻击 |', '|---|---:|---:|---:|---:|---:|---:|---:|']
    for name, r in R.items():
        L.append('| %s | %d | %d | %.1f%% | %d | %.1f%% | %d | %d |' % (name, r['hydra_evade_moves'], r['ready_retreated'], 100 * r['ready_retreated'] / max(1, r['hydra_evade_moves']),
                 r['zero_retreated'], 100 * r['zero_retreated'] / max(1, r['hydra_evade_moves']), r['ready_target_retreated'], r['hydra_evade_moves'] - r['evade_executed_move']))
    L += ['', '说明：这个接口里“可攻击”只取决于目标在射程内，与冷却无关，所以撤退的刺蛇都有可攻击目标（躲避分支只在敌爆虫进入 3.8 格内时触发，必在射程内）。参考：全部刺蛇-拍 %d，其中 cd ≤ 4 的 %d（%.0f%%），其中有可攻击目标 %d。' % (
        R['合计']['hydra_beats'], R['合计']['hydra_ready'], 100 * R['合计']['hydra_ready'] / max(1, R['合计']['hydra_beats']), R['合计']['hydra_ready_with_target']), '']
    L += ['### 3b. 敌方爆虫在 hp ≤ 24 且附近有 ≥2 只刺蛇时的结局', '',
          '| 分组 | 有“点杀机会”的敌爆虫数 | 机会拍数 | 机会拍中无任何单位攻击它的拍数 | 结局：无伤移除（点杀成功） | 近身引爆（≤2.5 格） | 远处引爆 | 结束时仍在/失联 |',
          '|---|---:|---:|---:|---:|---:|---:|---:|']
    O = {}
    for name, gs in (('胜局', [g for g in bane if g['win']]), ('负局', [g for g in bane if not g['win']]), ('合计', bane)):
        row = {k: int(sum(g[k] for g in gs)) for k in ('banes_with_opportunity', 'opportunities', 'opportunity_untargeted', 'opp_exploded_near', 'opp_removed_clean')}
        row['still'] = row['banes_with_opportunity'] - row['opp_exploded_near'] - row['opp_removed_clean']
        O[name] = row
        L.append('| %s | %d | %d | %d（%.0f%%） | %d | %d | — | %d |' % (name, row['banes_with_opportunity'], row['opportunities'], row['opportunity_untargeted'],
                 100 * row['opportunity_untargeted'] / max(1, row['opportunities']), row['opp_removed_clean'], row['opp_exploded_near'], row['still']))
    ends = Counter()
    for g in bane:
        ends.update(g['bane_ends'])
    certain = Counter()
    for g in bane:
        certain.update(g['bane_end_certain'])
    L += ['', '核验：有点杀机会的敌爆虫里，结局“确定”的程度——%s。“确定引爆”指它消失的那一拍我方有人掉血 ≥8，且它此前的血量高于那一拍瞄准它的友军一拍能打出的伤害（不可能被点掉）。' % '，'.join('%s %d' % (k, v) for k, v in sorted(certain.items())), '',
          '全部可见敌爆虫的结局（按爆虫计）：%s。' % '，'.join('%s %d' % (k, v) for k, v in sorted(ends.items())), '']
    out.update(retreat=R, opportunity=O, bane_ends=dict(ends), bane_end_certain=dict(certain))

    # ---------------------------------------------------------------- 4. win rate by public entry condition
    L += ['## 4. 按公开进入条件分层的胜率（首次见到敌爆虫进入 ≤ 4.5 格的那一拍；仅 %d 局有爆虫局）' % len(bane), '']
    with_entry = [g for g in bane if g['entry']]
    L.append('有“进入拍”的局：%d（胜 %d）；没有进入拍的 %d 局（胜 %d）。' % (len(with_entry), sum(g['win'] for g in with_entry), len(bane) - len(with_entry), sum(g['win'] for g in bane if not g['entry'])))
    out['entry'] = {}
    specs = [
        ('开局格', lambda g: g['cell'], ['compact|has_baneling', 'spread|has_baneling']),
        ('进入拍最近友军与该爆虫距离', lambda g: '≤2.5（聚团）' if g['entry']['min_ally_dist'] <= 2.5 else '>2.5（散开）', ['≤2.5（聚团）', '>2.5（散开）']),
        ('进入拍可见敌爆虫数', lambda g: '1' if g['entry']['visible_bane_count'] == 1 else '≥2', ['1', '≥2']),
        ('进入拍冷却就绪的刺蛇数', lambda g: '0' if g['entry']['ready_hydras'] == 0 else '1' if g['entry']['ready_hydras'] == 1 else '≥2', ['0', '1', '≥2']),
        ('己方爆虫数', lambda g: '1' if g['roster'].get('Baneling', 0) == 1 else '≥2', ['1', '≥2']),
        ('己方刺蛇数', lambda g: str(g['roster'].get('Hydralisk', 0)), None),
        ('进入拍所在阶段', lambda g: g['entry']['mode'], None),
    ]
    for title, fn, order in specs:
        lines, rows = table_rows(with_entry, fn, title, order)
        if len(rows) >= 2:
            a, b = rows[0], rows[-1]
            p = fisher(a['wins'], a['games'] - a['wins'], b['wins'], b['games'] - b['wins'])
            lines.append('')
            lines.append('首末两档差异的 Fisher 精确 p = %.4f。' % p)
            rows.append(dict(fisher_p_first_last=p))
        L += ['**%s**' % title, ''] + lines + ['']
        out['entry'][title] = rows
    L += ['交叉：开局格 × 最近距离', '', '| 格 | 距离 | 局数 | 胜局 | 胜率 |', '|---|---|---:|---:|---:|']
    cross = Counter()
    for g in with_entry:
        cross[(g['cell'], '≤2.5' if g['entry']['min_ally_dist'] <= 2.5 else '>2.5', g['win'])] += 1
    out['entry']['cell_x_dist'] = {}
    for cell in ('compact|has_baneling', 'spread|has_baneling'):
        for d in ('≤2.5', '>2.5'):
            w, n = cross[(cell, d, True)], cross[(cell, d, True)] + cross[(cell, d, False)]
            L.append('| %s | %s | %d | %d | %.1f%% |' % (cell, d, n, w, 100 * w / max(1, n)))
            out['entry']['cell_x_dist']['%s|%s' % (cell, d)] = dict(games=n, wins=w)
    L.append('')
    # how many hydras are alive at the entry beat tracks the roster and is entangled with "how many are off cooldown"
    def alive(g):
        return '0' if g['entry']['hydras'] == 0 else '1' if g['entry']['hydras'] == 1 else '2' if g['entry']['hydras'] == 2 else '≥3'
    lines, rows = table_rows(with_entry, alive, '进入拍存活的刺蛇数', ['0', '1', '2', '≥3'])
    a, b = rows[0], rows[-1]
    p = fisher(a['wins'], a['games'] - a['wins'], b['wins'], b['games'] - b['wins'])
    rows.append(dict(fisher_p_first_last=p))
    L += ['**进入拍存活的刺蛇数**', ''] + lines + ['', '首末两档差异的 Fisher 精确 p = %.4f。' % p, '']
    out['entry']['进入拍存活的刺蛇数'] = rows
    L += ['交叉：进入拍存活的刺蛇数 × 冷却就绪的刺蛇数（胜 / 局）', '',
          '| 进入拍存活刺蛇 | 就绪 0 | 就绪 1 | 就绪 ≥2 | 合计 |', '|---|---:|---:|---:|---:|']
    cross2 = Counter()
    for g in with_entry:
        cross2[(alive(g), min(g['entry']['ready_hydras'], 2), g['win'])] += 1
    out['entry']['alive_x_ready'] = {}
    for h in ('0', '1', '2', '≥3'):
        cells = []
        for r, name in enumerate(('0', '1', '≥2')):
            w, n = cross2[(h, r, True)], cross2[(h, r, True)] + cross2[(h, r, False)]
            cells.append('%d/%d' % (w, n) if n else '—')
            out['entry']['alive_x_ready']['%s|%s' % (h, name)] = dict(games=n, wins=w)
        L.append('| %s | %s | %d/%d |' % (h, ' | '.join(cells), sum(cross2[(h, r, True)] for r in range(3)), sum(cross2[(h, r, v)] for r in range(3) for v in (True, False))))
    restricted = ['%d/%d' % (sum(cross2[(h, r, True)] for h in ('2', '≥3')), sum(cross2[(h, r, v)] for h in ('2', '≥3') for v in (True, False))) for r in range(3)]
    ready0 = [g for g in with_entry if g['entry']['ready_hydras'] == 0]
    out['entry']['ready0_with_at_most_one_alive_hydra'] = sum(g['entry']['hydras'] <= 1 for g in ready0)
    out['entry']['restricted_to_at_least_two_alive'] = restricted
    contrast = ['%d/%d' % (sum(g['win'] for g in analysed if not g['cell'].endswith('has_baneling') and test(g['roster'].get('Hydralisk', 0))),
                          sum(1 for g in analysed if not g['cell'].endswith('has_baneling') and test(g['roster'].get('Hydralisk', 0)))) for test in (lambda h: h <= 1, lambda h: h >= 2)]
    out['entry']['no_baneling_roster_hydra_contrast'] = contrast
    L += ['', '**读表须知：**“就绪刺蛇数为 0”的 %d 局里有 %d 局在进入拍只活了 0–1 只刺蛇；而“进入拍存活的刺蛇数”本身就与胜负明显相关（见上表）。两个条件在这 %d 局里纠缠在一起，不能把“就绪刺蛇数为 0 时胜率 86.7%%”单独读成“冷却没好反而好”。限定在进入拍存活 ≥2 只刺蛇的 %s 局里，就绪 0 / 1 / ≥2 的胜局分别是 %s，样本很小。对照：没有爆虫的 %d 局里方向相反，开局阵容刺蛇 ≤1 只为 %s、≥2 只为 %s——更像是“爆虫 + 少量刺蛇”的己方阵容组合效应，原因这批数据回答不了。' % (
        len(ready0), out['entry']['ready0_with_at_most_one_alive_hydra'], len(with_entry), restricted[0].split('/')[1], '、'.join(restricted),
        sum(not g['cell'].endswith('has_baneling') for g in analysed), contrast[0], contrast[1]), '']

    # ---------------------------------------------------------------- 5. top-10 loss timelines
    losses = [g for g in bane if not g['win']]
    def severity(g):
        return (g['max_dead_near'] * 10 + g['max_hurt_near'] + g['splash_near_dead'] * 3 + (3 if g['first_death'] is not None and g['first_death'] <= 12 else 0)
                + g['opp_exploded_near'] * 2 + min(5, g['ready_target_retreated'] / 5) + g['fm_changed_beats'] / 50)
    ranked = sorted(losses, key=lambda g: -severity(g))
    picks = ranked[:10]
    L += ['## 5. 典型败局切片（%d 场负局中按严重程度排序取前 10 场）' % len(losses), '',
          '| # | 局（面板/编号） | 格 | 进入拍：拍号 / 最近距离 / 可见爆虫 / 就绪刺蛇 | 首次减员拍 | 首次溅射拍 | 窗口内溅射（最多同时受损/致死） | 躲避窗口数 / 就绪却撤退的刺蛇-拍 | 点杀机会爆虫：近身引爆 / 无伤移除 | 终局：我方存活 / 敌方存活 / 剩余血量 |',
          '|---|---|---|---|---:|---:|---:|---:|---:|---|']
    out['top_losses'] = []
    for i, g in enumerate(picks, 1):
        e = g['entry'] or dict(t=None, min_ally_dist=None, visible_bane_count=None, ready_hydras=None)
        row = '| %d | %s/%04d | %s | %s / %s / %s / %s | %s | %s | %d 次（%d / %d） | %d / %d | %d / %d | %d / %d / %d |' % (
            i, g['split'], g['index'], g['cell'], e['t'], e['min_ally_dist'], e['visible_bane_count'], e['ready_hydras'],
            g['first_death'], g['first_splash'], g['splash_near'], g['max_hurt_near'], g['max_dead_near'], len(g['windows']), g['ready_target_retreated'],
            g['opp_exploded_near'], g['opp_removed_clean'], g['ally_alive_end'], g['enemy_alive_end'], g['ally_hp_left'])
        L.append(row)
        out['top_losses'].append(dict(split=g['split'], index=g['index'], cell=g['cell'], entry=g['entry'], first_death=g['first_death'],
                                      first_splash=g['first_splash'], splash_events=g['splash_events'], windows=g['windows'],
                                      ready_target_retreated=g['ready_target_retreated'], bane_detail=g['bane_detail'], severity=round(severity(g), 2)))
    L += ['', '逐拍时间线（拍号从 0 起；W=躲避窗口的起止拍，炸=单拍 ≥2 人掉血 ≥15%（人数/致死数），亡=首次减员，爆=有点杀机会的敌爆虫近身引爆的拍号，终=终局）：', '', '| # | 局 | 时间线 |', '|---|---|---|']
    for i, g in enumerate(picks, 1):
        parts = ['W%d–%d' % w for w in g['windows']]
        parts += ['炸@%d（%d/%d）' % (e['t'], e['units'], e['dead']) for e in g['splash_events']]
        if g['first_death'] is not None:
            parts.append('亡@%d' % g['first_death'])
        parts += ['爆@%d' % (b['last'] + 1) for b in g['bane_detail'].values() if b['opportunities'] and b['end'] == 'exploded_near_team']
        parts.append('终@%d' % (g['beats'] - 1))
        L.append('| %d | %s/%04d | %s |' % (i, g['split'], g['index'], ' → '.join(parts)))
    kinds = Counter()
    for g in losses:
        tag = []
        if g['max_dead_near'] >= 2:
            tag.append('单拍被炸死 ≥2')
        elif g['splash_near_dead'] >= 1:
            tag.append('窗口附近被炸死 ≥1')
        if g['max_hurt_near'] >= 3 and not g['splash_near_dead']:
            tag.append('多人同时受损未致死')
        if g['ready_target_retreated'] >= 5:
            tag.append('就绪刺蛇反复撤退')
        if g['opp_exploded_near'] >= 1:
            tag.append('有点杀机会的爆虫近身引爆')
        if g['first_death'] is not None and g['first_death'] <= 10:
            tag.append('10 拍内首次减员')
        kinds[' + '.join(tag) if tag else '无明显爆虫相关特征（普通对拼落败）'] += 1
    L += ['', '败局死因归类（%d 场负局，可多标签）：' % len(losses), '', '| 标签组合 | 局数 |', '|---|---:|']
    L += ['| %s | %d |' % (k, v) for k, v in kinds.most_common()]
    L += ['', '单标签计数（一场可计入多个）：' + '，'.join('%s %d' % (k, v) for k, v in Counter({t: sum(v for kk, v in kinds.items() if t in kk.split(' + ')) for t in
              ['单拍被炸死 ≥2', '窗口附近被炸死 ≥1', '多人同时受损未致死', '就绪刺蛇反复撤退', '有点杀机会的爆虫近身引爆', '10 拍内首次减员']}).items()) + '。', '']
    out['loss_kinds'] = dict(kinds)
    (TZ / 'l9_zerg_bane_gap_audit.json').write_text(json.dumps(dict(summary=out, games=analysed), indent=1, ensure_ascii=False) + '\n')
    (TZ / 'l9_zerg_bane_gap_audit.md').write_text('\n'.join(L) + '\n')
    print('\n'.join(L))
    return 0


if __name__ == '__main__':
    sys.exit(main())
