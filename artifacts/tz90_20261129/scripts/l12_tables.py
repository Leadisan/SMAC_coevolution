"""Work order #L-12: evaluation tables, per-generation curves and the automatic stage-2 gates (rules fixed in advance).
  l12_tables.py g00            warm start against bc_s3_h128 (L-9), incumbent and BEST_Z_EXPERT
  l12_tables.py arms           every m_* arm at g04 / g08 / g12 on z_dev12 (600): wins, Wilson CI, pairings against the warm
                               start, BEST_Z_EXPERT and the same-seed obs+sparse baseline; plus the curve summary
  l12_tables.py gate N         N = 1: pick BEST_TREATMENT (highest g12 wins among ctde_sparse / obs_native / ctde_native; ties
                               keep that order) and, if the run is younger than 4.4 h, insert the seed-202 pair into the plan;
                               N = 2: seed 303 of the treatment if < 5.3 h; N = 3: seed 303 of the baseline if < 5.8 h
Games are matched by sc2_seed. References by seed: BEST_Z_EXPERT = runs/<split>/z_v1_clean_fm48, incumbent = runs/<split>/incumbent."""
import json, os, sys, time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import l10_phase3 as p3   # noqa: E402  games / pair / wilson (L-10, unchanged)

TZ = p3.TZ; RS = TZ.parents[1]; S = TZ.parent / 'protoss95_glm_20261125'
ROOT = S / 'rl_v4/runs/l12_g11_stageA'; PARTS = TZ / 'scripts/l12_state/parts'; STATE = TZ / 'scripts/l12_state'; PLAN = TZ / 'scripts/l12_plan.json'
T0 = int(os.environ.get('L12_T0', 0)); CFG = ('obs_sparse', 'ctde_sparse', 'obs_native', 'ctde_native'); TREATMENTS = ('ctde_sparse', 'obs_native', 'ctde_native')
GATES = (1, 4.4, 2, 5.3, 3, 5.8)


def manifest_dev():
    m = json.loads((TZ / 'manifests/z_dev12.json').read_text())['episodes']
    return {ep['sc2_seed']: ('z_dev', i) if i < 300 else ('z_dev2', i - 300) for i, ep in enumerate(m)}


def references():
    out = {}
    for tag, name in (('z_v1_clean_fm48', 'BEST_Z_EXPERT'), ('incumbent', 'incumbent')):
        g = {}
        for seed, (split, i) in manifest_dev().items():
            p = TZ / 'runs' / split / tag / ('%04d' % i) / 'result.json'
            if p.is_file():
                r = json.loads(p.read_text()); g[seed] = dict(won=r['outcome'] == 'win', compact=r['compact'], cell=('compact' if r['compact'] else 'spread') + ('|bane' if 'Baneling' in r['init_roster'] else '|nobane'))
        out[name] = g
    b = {}
    for split in ('z_dev', 'z_dev2'):
        for path in sorted((S / 'rl_v4/runs/l9_bc_zerg/base_bc_s3_h128' / ('eval_%s' % split)).glob('*/[0-9][0-9][0-9][0-9][0-9]_*/result.json')):   # L-7 used NNNNN_0
            r = json.loads(path.read_text())
            b[r['sc2_seed']] = dict(won=r['outcome'] == 'win')
    out['bc_s3_h128'] = b
    return out


def fmt(x):
    return '%d / %d / %+d / %.4f' % (x['rescued'], x['lost'], x['net'], x['p'])


def line(label, g, ref, base):
    keys = sorted(g)
    a = p3.pair(ref['BEST_Z_EXPERT'], g, keys) if all(s in ref['BEST_Z_EXPERT'] for s in keys) else None
    lo, hi = p3.wilson(sum(v['won'] for v in g.values()), len(g))
    return '| %s | %d（%.1f%%，%.1f–%.1f） | %s | %s | %s |' % (label, sum(v['won'] for v in g.values()), 100 * sum(v['won'] for v in g.values()) / max(1, len(g)), 100 * lo, 100 * hi,
             fmt(p3.pair(ref['bc_s3_h128'], g, sorted(set(g) & set(ref['bc_s3_h128'])))) if set(g) <= set(ref['bc_s3_h128']) else '（%d 局可比：%s）' % (len(set(g) & set(ref['bc_s3_h128'])), fmt(p3.pair(ref['bc_s3_h128'], g, sorted(set(g) & set(ref['bc_s3_h128']))))), fmt(a), fmt(p3.pair(base, g, keys)) if base else '—')


def g00():
    ref = references(); g = p3.games(ROOT / 'zerg_cam_bc/eval_g00') if (ROOT / 'zerg_cam_bc/eval_g00/summary.json').is_file() else {}
    L = ['# 热启动 zerg_cam_bc（g00）在 z_dev12 600 局上的对照', '', '| 策略 | 600 局胜（Wilson 95% CI） | 对 bc_s3_h128：救/丢/净/p | 对 BEST_Z_EXPERT 401 | 对 incumbent 371 |', '|---|---|---|---|---|']
    for name, gg in (('bc_s3_h128', ref['bc_s3_h128']), ('incumbent', ref['incumbent']), ('BEST_Z_EXPERT', ref['BEST_Z_EXPERT'])):
        keys = sorted(set(gg) & set(ref['BEST_Z_EXPERT']))
        L.append('| %s | %d | %s | %s | %s |' % (name, sum(v['won'] for v in gg.values()), '—' if name != 'bc_s3_h128' else fmt(p3.pair(ref['bc_s3_h128'], gg, sorted(set(gg) & set(ref['incumbent'])))) if name == 'bc_s3_h128' else '—', fmt(p3.pair(ref['BEST_Z_EXPERT'], gg, keys)) if name != 'BEST_Z_EXPERT' else '—', fmt(p3.pair(ref['incumbent'], gg, keys)) if name != 'incumbent' else '—'))
    if g:
        L.append(line('**zerg_cam_bc（g00）**', g, ref, None) + '— |')
    L.append(''); (PARTS / 'l12_g00.md').write_text('\n'.join(L) + '\n'); print('\n'.join(L)); return 0


def arms():
    ref = references(); g00 = p3.games(ROOT / 'zerg_cam_bc/eval_g00') if (ROOT / 'zerg_cam_bc/eval_g00/summary.json').is_file() else None
    L = ['# 各臂在 z_dev12 600 局上的贪心评估（同种子、同开局区间、同采样种子）', '',
         '| 臂（种子） | 检查点 | 600 局胜（Wilson 95% CI） | 对热启动 zerg_cam_bc：救/丢/净/p | 对 BEST_Z_EXPERT 401 | 对同种子 obs+sparse：救/丢/净/p | 集中·有爆虫 / 分散·有爆虫 / 集中·无 / 分散·无（胜局） |', '|---|---|---|---|---|---|---|']
    out = {}
    dirs = sorted(p for p in ROOT.glob('m_*') if (p / 'arm_state.json').is_file())
    for d in dirs:
        seed = int(d.name.rsplit('_s', 1)[1])
        for gen in (4, 8, 12):
            block = d / ('eval_g%02d' % gen)
            if not (block / 'summary.json').is_file():
                continue
            g = p3.games(block); bb = ROOT / ('m_obs_sparse_s%d' % seed) / ('eval_g%02d' % gen)
            base = p3.games(bb) if bb != block and (bb / 'summary.json').is_file() else None
            exp = ref['BEST_Z_EXPERT']; keys = sorted(set(g) & set(exp))
            cells = ' / '.join(str(sum(v['won'] for s, v in g.items() if s in exp and exp[s]['cell'] == c)) for c in ('compact|bane', 'spread|bane', 'compact|nobane', 'spread|nobane'))
            lo, hi = p3.wilson(sum(v['won'] for v in g.values()), len(g))
            out['%s_g%02d' % (d.name, gen)] = dict(wins=sum(v['won'] for v in g.values()), games=len(g), vs_g00=p3.pair(g00, g, sorted(g)) if g00 else None, vs_expert=p3.pair(exp, g, keys),
                                                   vs_base=p3.pair(base, g, sorted(set(g) & set(base))) if base else None, wilson95=[lo, hi])
            L.append('| %s | g%02d | %d（%.1f%%，%.1f–%.1f） | %s | %s | %s | %s |' % (d.name, gen, out['%s_g%02d' % (d.name, gen)]['wins'], 100 * out['%s_g%02d' % (d.name, gen)]['wins'] / 600, 100 * lo, 100 * hi,
                         fmt(out['%s_g%02d' % (d.name, gen)]['vs_g00']) if g00 else '—', fmt(out['%s_g%02d' % (d.name, gen)]['vs_expert']), fmt(out['%s_g%02d' % (d.name, gen)]['vs_base']) if base else '—', cells))
    L += ['', '## 逐代诊断（每代两个 epoch 的均值；ctde 首代另列 epoch 1）', '',
          '| 臂 | 代 | 采样胜局 / 400 | approx_kl | per_agent 裁剪率 | 策略熵 | value_loss | ctde_value_mse | ctde_explained_variance | 实际 native 系数 | native_reward_mean_per_ep | native_reward_abs_mean_per_ep | 采样秒 / 训练秒 | 告警 |',
          '|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|---|']
    for d in dirs:
        cf = d / 'curve.jsonl'
        if not cf.is_file():
            continue
        for row in map(json.loads, cf.read_text().splitlines()):
            m, e = row['means'], row.get('epoch1') or {}
            f = lambda k: '—' if m.get(k) is None else ('%.4g' % m[k])   # noqa: E731
            L.append('| %s | g%02d | %d | %s | %s | %s | %s | %s | %s%s | %s | %s | %s | %s / %s | %s |' % (
                d.name, row['gen'], row['wins'], f('approx_kl'), f('per_unit_clip_fraction') if 'per_unit_clip_fraction' in m else f('clip_fraction'), f('entropy'), f('value_loss'), f('ctde_value_mse'),
                f('ctde_explained_variance'), ('（首代 epoch1 %s）' % ('%.4g' % e['ctde_explained_variance']) if e.get('ctde_explained_variance') is not None else '') if row['gen'] == 1 else '',
                f('native_reward_coef'), f('native_reward_mean_per_ep'), f('native_reward_abs_mean_per_ep'), row.get('sample_s'), row.get('train_s'), '；'.join(row.get('warnings') or []) or '—'))
    L.append(''); (PARTS / 'l12_arms.md').write_text('\n'.join(L) + '\n'); (PARTS / 'l12_arms.json').write_text(json.dumps(out, indent=1) + '\n'); print('\n'.join(L)); return 0


def gate(n):
    hour_limit = dict(zip(GATES[0::2], GATES[1::2]))[n]
    need = ['m_%s_s101' % c for c in CFG] if n == 1 else (['m_obs_sparse_s202', 'm_%s_s202' % best()] if n == 2 else ['m_%s_s303' % best()])
    done = {a: (ROOT / a / 'eval_g12/summary.json').is_file() for a in need}
    record = dict(gate=n, elapsed_h=round((time.time() - T0) / 3600, 3), limit_h=hour_limit, required=need, complete=done, inserted=[])
    if not all(done.values()):
        record['skipped'] = 'stage not complete'
    else:
        if n == 1:
            wins = {c: json.loads((ROOT / ('m_%s_s101' % c) / 'eval_g12/summary.json').read_text())['wins'] for c in TREATMENTS}
            record.update(g12_wins=wins, best_treatment=max(TREATMENTS, key=lambda c: wins[c]))
        treatment = record.get('best_treatment') or best()
        (STATE / 'best_treatment.json').write_text(json.dumps(dict(treatment=treatment, g12_wins=record.get('g12_wins'))) + '\n')
        new_names = ['m_obs_sparse_s202', 'm_%s_s202' % treatment] if n == 1 else (['m_%s_s303' % treatment] if n == 2 else ['m_obs_sparse_s303'])
        if record['elapsed_h'] >= hour_limit:
            record['skipped'] = 'time gate: %.2f h >= %.1f h' % (record['elapsed_h'], hour_limit)
        else:
            plan = json.loads(PLAN.read_text()); names = {s['name'] for s in plan}
            anchor = next(i for i, s in enumerate(plan) if s['name'] == 'gate%d' % n) + 1
            new = [dict(name='a_' + a, cmd=['{SC2PY}', 'scripts/l12_arms.py', '--arm', a], sc2=True, gpu=True, timeout_min=130, on_fail='continue') for a in new_names if 'a_' + a not in names]
            plan[anchor:anchor] = new; PLAN.write_text(json.dumps(plan, indent=1, ensure_ascii=False) + '\n'); record['inserted'] = [s['name'] for s in new]
    record['best_treatment'] = best() if (STATE / 'best_treatment.json').is_file() else record.get('best_treatment')
    if record.get('best_treatment'):
        (STATE / 'best_treatment.json').write_text(json.dumps(dict(treatment=record['best_treatment'], g12_wins=record.get('g12_wins'))) + '\n')
    (STATE / ('gate%d.json' % n)).write_text(json.dumps(record, indent=1) + '\n'); print(json.dumps(record)); return 0


def best():
    p = STATE / 'best_treatment.json'
    return json.loads(p.read_text())['treatment'] if p.is_file() else None


if __name__ == '__main__':
    cmd = sys.argv[1]
    sys.exit(g00() if cmd == 'g00' else arms() if cmd == 'arms' else gate(int(sys.argv[2])))
