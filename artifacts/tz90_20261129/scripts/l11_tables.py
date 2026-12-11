"""Work order #L-11: the full diagnostic table of every t_v3 arm on the development set (t_dev 300 + t_dev2 300).

  l11_tables.py --out FILE.md --json FILE.json TAG=ARM [TAG=ARM ...]

Per arm: all 600 games (Wilson 95% CI) with the same-opening pairing against t_v2_conf_nofm (rescued / lost / net /
exact McNemar p); the no-Medivac games (363) checked game by game AND command by command against the baseline traces
(zero interference); the Medivac-mirror games (237); the four opening cells; and, on the 237 Medivac games, the
mechanism process: who got the first kill, when our first unit fell, how much the Medivac actually healed, where it
stood relative to the bio core, how often ready units were moved instead of firing. The baseline column is computed
from the historical records and the L-9 traces of the same games.
"""
import argparse
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import l11_common as c   # noqa: E402


def mean(values):
    values = [v for v in values if v is not None]
    return float(np.mean(values)) if values else float('nan')


def analyse(tag, arm, base):
    cand = {s: c.load(tag, s) for s in c.SPLITS}
    if any(len(cand[s]) != 300 for s in c.SPLITS):
        return None
    keys = [(s, i) for s in c.SPLITS for i in range(300)]
    has_med = {k: c.has_med(base[k[0]][k[1]]) for k in keys}
    quiet = [k for k in keys if not has_med[k]]
    mirror = [k for k in keys if has_med[k]]
    flat = lambda d, ks: {('%s|%04d' % k): d[k[0]][k[1]]['outcome'] == 'win' for k in ks}   # noqa: E731
    B, C = flat(base, keys), flat(cand, keys)
    def pair(ks):
        r = sum(C['%s|%04d' % k] and not B['%s|%04d' % k] for k in ks)
        l = sum(B['%s|%04d' % k] and not C['%s|%04d' % k] for k in ks)
        return dict(n=len(ks), base_wins=sum(B['%s|%04d' % k] for k in ks), cand_wins=sum(C['%s|%04d' % k] for k in ks), rescued=r, lost=l, net=r - l, p=c.mcnemar(r, l))
    same = [k for k in quiet if c.same_game(cand[k[0]][k[1]], base[k[0]][k[1]])]
    action_same = [k for k in quiet if k in same and c.acts(tag, k[0], k[1]) == c.acts(c.BASE_TRACE, k[0], k[1])]
    allp = pair(keys)
    lo, hi = c.wilson(allp['cand_wins'], allp['n'])
    def mech(getter_c, getter_b, ks):
        return dict(cand=mean([getter_c(k) for k in ks]), base=mean([getter_b(k) for k in ks]))
    def count_first(side, ks, which):
        return sum(c.first_kill((cand if side == 'cand' else base)[k[0]][k[1]]) == which for k in ks)
    forward_cache = {}
    def forward(side, k):
        if k not in forward_cache:
            forward_cache[k] = (c.med_forward(tag, k[0], k[1]), c.med_forward(c.BASE_TRACE, k[0], k[1]))
        return forward_cache[k][0 if side == 'cand' else 1]
    med_alive = lambda side, k: any(t == c.MEDIVAC and hp > 0 for t, hp in (cand if side == 'cand' else base)[k[0]][k[1]]['ally_terminal'])   # noqa: E731
    row = dict(
        tag=tag, arm=arm, switches=sorted(c.switches(arm)),
        all=dict(pair=allp, wilson95=[lo, hi]),
        no_medivac=dict(n=len(quiet), identical_games=len(same), action_identical=len(action_same), pair=pair(quiet),
                        changed=['%s|%04d' % k for k in quiet if k not in same][:12]),
        medivac=dict(pair=pair(mirror)),
        cells={name: pair([k for k in keys if c.cell_of(base[k[0]][k[1]]) == c.cell_key(compact, med)]) for name, compact, med in c.CELLS},
        mechanism=dict(
            first_kill_ours=dict(cand=count_first('cand', mirror, 'ours'), base=count_first('base', mirror, 'ours')),
            first_kill_theirs=dict(cand=count_first('cand', mirror, 'theirs'), base=count_first('base', mirror, 'theirs')),
            first_ally_death_beat=mech(lambda k: cand[k[0]][k[1]].get('first_ally_death'), lambda k: base[k[0]][k[1]].get('first_ally_death'), mirror),
            first_enemy_death_beat=mech(lambda k: cand[k[0]][k[1]].get('first_enemy_death'), lambda k: base[k[0]][k[1]].get('first_enemy_death'), mirror),
            heal_hp=mech(lambda k: cand[k[0]][k[1]].get('med_total_hp_healed'), lambda k: base[k[0]][k[1]].get('med_total_hp_healed'), mirror),
            heal_beats=mech(lambda k: cand[k[0]][k[1]].get('med_heal_beats'), lambda k: base[k[0]][k[1]].get('med_heal_beats'), mirror),
            med_forward=mech(lambda k: forward('cand', k), lambda k: forward('base', k), mirror),
            ready_not_fire=mech(lambda k: cand[k[0]][k[1]].get('ready_not_fire'), lambda k: base[k[0]][k[1]].get('ready_not_fire'), mirror),
            medivac_alive_end=dict(cand=sum(med_alive('cand', k) for k in mirror), base=sum(med_alive('base', k) for k in mirror)),
            steps=mech(lambda k: cand[k[0]][k[1]]['steps'], lambda k: base[k[0]][k[1]]['steps'], mirror),
            enemy_hp_left=mech(lambda k: cand[k[0]][k[1]]['enemy_hp_left'], lambda k: base[k[0]][k[1]]['enemy_hp_left'], mirror),
            one_sided_losses=dict(cand=sum(not C['%s|%04d' % k] and cand[k[0]][k[1]]['enemy_hp_left'] >= 150 for k in mirror),
                                  base=sum(not B['%s|%04d' % k] and base[k[0]][k[1]]['enemy_hp_left'] >= 150 for k in mirror)),
            losses=dict(cand=sum(not C['%s|%04d' % k] for k in mirror), base=sum(not B['%s|%04d' % k] for k in mirror))),
        errors=int(sum(int(cand[k[0]][k[1]].get('errors') or 0) for k in keys)),
        quiet_passed=len(same) == len(quiet) == 363 and len(action_same) == len(quiet) and pair(quiet)['net'] == 0)
    return row


def render(rows):
    L = ['# t_v3 各臂在开发集 600 局上的完整诊断（基线 t_v2_conf_nofm 530/600）', '',
         '## 总览', '',
         '| 臂 | 开关 | 600 局胜（Wilson 95% CI） | 对基线：救 / 丢 / 净 / 精确 McNemar p | 无医疗艇 363 局：逐局一致 / 逐指令一致 / 净差 | 医疗艇镜像 237 局：胜（基线 200）/ 净 / p | 集中·有医疗艇 116：胜 / 净 | 分散·有医疗艇 121：胜 / 净 | 集中·无医疗艇 182：胜 / 净 | 分散·无医疗艇 181：胜 / 净 |',
         '|---|---|---|---|---|---|---|---|---|---|']
    for r in rows:
        a, q, m, cells = r['all'], r['no_medivac'], r['medivac'], r['cells']
        L.append('| %s | %s | %d（%.1f%%，%.1f–%.1f） | %d / %d / %+d / %.4f | %d / %d / %+d%s | %d / %+d / %.4f | %s |' % (
            r['tag'], '、'.join(r['switches']) or '全关', a['pair']['cand_wins'], 100 * a['pair']['cand_wins'] / a['pair']['n'], 100 * a['wilson95'][0], 100 * a['wilson95'][1],
            a['pair']['rescued'], a['pair']['lost'], a['pair']['net'], a['pair']['p'], q['identical_games'], q['action_identical'], q['pair']['net'], '' if r['quiet_passed'] else ' **未通过**',
            m['pair']['cand_wins'], m['pair']['net'], m['pair']['p'], ' | '.join('%d / %+d' % (cells[name]['cand_wins'], cells[name]['net']) for name, _, _ in c.CELLS)))
    L += ['', '## 机制过程核查（医疗艇镜像 237 局；基线列取同一批对局的历史记录与 L-9 轨迹）', '',
          '| 臂 | 我方先拿首杀（局） | 敌方先拿首杀（局） | 我方首次减员拍（均值） | 首次击杀拍（均值） | 实际治疗量 HP（均值） | 治疗指令拍数（均值） | 医疗艇前向距离（均值，正 = 靠近敌方） | 就绪却移动的拍数（均值） | 医疗艇活到终局（局） | 总拍数（均值） | 一边倒败局（敌方剩余 ≥150） | 败局数 | 记录到的 errors |',
          '|---|---|---|---|---|---|---|---|---|---|---|---|---|---|']
    if rows:
        m0 = rows[0]['mechanism']
        L.append('| （基线 t_v2_conf_nofm） | %d | %d | %.1f | %.1f | %.1f | %.1f | %.2f | %.2f | %d | %.1f | %d | %d | 0 |' % (
            m0['first_kill_ours']['base'], m0['first_kill_theirs']['base'], m0['first_ally_death_beat']['base'], m0['first_enemy_death_beat']['base'], m0['heal_hp']['base'], m0['heal_beats']['base'],
            m0['med_forward']['base'], m0['ready_not_fire']['base'], m0['medivac_alive_end']['base'], m0['steps']['base'], m0['one_sided_losses']['base'], m0['losses']['base']))
    for r in rows:
        m = r['mechanism']
        L.append('| %s | %d | %d | %.1f | %.1f | %.1f | %.1f | %.2f | %.2f | %d | %.1f | %d | %d | %d |' % (
            r['tag'], m['first_kill_ours']['cand'], m['first_kill_theirs']['cand'], m['first_ally_death_beat']['cand'], m['first_enemy_death_beat']['cand'],
            m['heal_hp']['cand'], m['heal_beats']['cand'], m['med_forward']['cand'], m['ready_not_fire']['cand'], m['medivac_alive_end']['cand'], m['steps']['cand'],
            m['one_sided_losses']['cand'], m['losses']['cand'], r['errors']))
    L.append('')
    return L


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('--out', required=True)
    parser.add_argument('--json', required=True)
    parser.add_argument('arms', nargs='+')
    a = parser.parse_args()
    base = {s: c.load(c.BASE, s) for s in c.SPLITS}
    rows, missing = [], []
    for spec in a.arms:
        tag, arm = spec.split('=', 1)
        row = analyse(tag, arm, base)
        (rows if row else missing).append(row or tag)
    L = render(rows)
    if missing:
        L += ['尚未凑满 600 局的臂：%s' % missing, '']
    text = '\n'.join(L) + '\n'
    Path(a.out).write_text(text)
    Path(a.json).write_text(json.dumps(dict(arms=rows, incomplete=missing), indent=1, ensure_ascii=False) + '\n')
    print(text)
    return 0 if not missing else 1


if __name__ == '__main__':
    sys.exit(main())
