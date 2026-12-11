"""Work order #L-13: evaluation tables (protoss nat1[0:1000] / sh1[0:600], zerg z_dev12), per-generation diagnostics and the
pre-written stage-3 gates.   l13_tables.py protoss | zerg | gate N
Games are matched by sc2_seed. References: frozen G = trials/games/<split>/k_kiteafter (fast.outcomes, game number = position+1),
g22 = rl_v3/runs/hybrid_g22/nat1_g22_neural and its 600-game sh1 record, zerg: zerg_cam_bc g00 and the L-12 g12 (352 / 346),
incumbent 371 and BEST_Z_EXPERT 401 (runs/<split>/z_v1_clean_fm48)."""
import json, os, sys, time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import l10_phase3 as p3   # noqa: E402  games / pair / wilson

TZ = p3.TZ; RS = TZ.parents[1]; S = TZ.parent / 'protoss95_glm_20261125'
sys.path.insert(0, str(S / 'trials')); import fast   # noqa: E402
ROOT = S / 'rl_v4/runs/l13_push'; L12R = S / 'rl_v4/runs/l12_g11_stageA'; PARTS = TZ / 'scripts/l13_state/parts'; STATE = TZ / 'scripts/l13_state'; PLAN = TZ / 'scripts/l13_plan.json'
T0 = int(os.environ.get('L13_T0', 0)); CTDE = ['--ctde-lr', '3e-4', '--value-clip', '0.2']


def f(x):
    return '—' if x is None else '%d / %d / %+d / %.4f' % (x['rescued'], x['lost'], x['net'], x['p'])


def seeds_of(manifest, count):
    return [ep['sc2_seed'] for ep in json.loads(Path(manifest).read_text())['episodes'][:count]]


def g_ref(split, count):
    o = fast.outcomes(split, 'k_kiteafter'); m = json.loads((S / 'trials/manifests' / (split + '.json')).read_text())['episodes']
    return {m[n - 1]['sc2_seed']: dict(won=o[n]['win']) for n in range(1, count + 1) if n in o}


def dir_ref(path, nested=True):
    out = {}
    for p in sorted(Path(path).glob('**/result.json' if nested else '*/[0-9][0-9][0-9][0-9][0-9]_*/result.json')):
        r = json.loads(p.read_text()); e = r.get('episode', r)
        if 'sc2_seed' in e and 'outcome' in e:
            out[e['sc2_seed']] = dict(won=e['outcome'] == 'win')
    return out


def cells(manifest, count):
    m = json.loads(Path(manifest).read_text())['episodes'][:count]; out = {}
    for ep in m:
        pts = ep['episode_config']['ally_start_positions']['item']
        spread = max(p3.math.dist(a, b) for a in pts for b in pts) > 6.0
        col = ep['episode_config']['team_gen']['ally_team'].count('colossus') > 0
        out[ep['sc2_seed']] = 'spread' if spread else 'compact', col
    return out


def block(arm, name, g):
    return ROOT / arm / ('eval_%s_g%02d' % (name, g))


def protoss():
    nat1, sh1 = S / 'trials/manifests/nat1.json', S / 'trials/manifests/sh1.json'
    G1, Gh = g_ref('nat1', 1000), g_ref('sh1', 600)
    g22 = dir_ref(S / 'rl_v3/runs/hybrid_g22/nat1_g22_neural')
    hard = S / 'rl_v3/runs/ppo_s3_f/g22/hard'
    g22h = dir_ref(hard) if hard.is_dir() and len(list(hard.rglob('result.json'))) == 600 else dir_ref(S / 'rl_v3/runs/hybrid_g22/sh1_H1')
    g22h_src = 'ppo_s3_f/g22/hard' if 'ppo_s3_f' in str(next(iter([]), '')) or (hard.is_dir() and len(list(hard.rglob('result.json'))) == 600) else 'hybrid_g22/sh1_H1（506/600；工单所列 514 的目录未找到）'
    shape = cells(nat1, 1000)
    L = ['# 神族：nat1[0:1000] 与 sh1[0:600]', '',
         '参照（逐局按种子配对）：冻结 G nat1 %d/1000、sh1 %d/600；g22 nat1 %d/1000、sh1 %d/600（来源 %s）。四格：集中·无巨像 284、集中·有巨像 207、分散·无巨像 301、分散·有巨像 208。' % (
             sum(v['won'] for v in G1.values()), sum(v['won'] for v in Gh.values()), sum(v['won'] for v in g22.values()), sum(v['won'] for v in g22h.values()), g22h_src), '',
         '| 臂 | 检查点 | nat1 1,000 局胜（Wilson 95%% CI） | 集中·无巨像 / 集中·有巨像 / 分散·无巨像 / 分散·有巨像（胜局；G 255 / 198 / 265 / 194） | 对 G 912：救/丢/净/p | 对 g22 875：救/丢/净/p | 对同种子 obs_sparse：救/丢/净/p | sh1 600 局胜（对 G %d：救/丢/净/p） |' % sum(v['won'] for v in Gh.values()),
         '|---|---|---|---|---|---|---|---|']
    out = {}
    for d in sorted(ROOT.glob('p_g22_*')):
        if not (d / 'arm_state.json').is_file():
            continue
        seed = d.name.rsplit('_s', 1)[1]
        for g in (8, 16):
            b = block(d.name, 'nat1', g)
            if not (b / 'summary.json').is_file():
                continue
            x = p3.games(b); keys = sorted(x)
            base = block('p_g22_obs_sparse_s' + seed, 'nat1', g); bb = p3.games(base) if base != b and (base / 'summary.json').is_file() else None
            w = sum(v['won'] for v in x.values()); lo, hi = p3.wilson(w, len(x))
            cl = ' / '.join(str(sum(v['won'] for s, v in x.items() if s in shape and shape[s] == c)) for c in (('compact', False), ('compact', True), ('spread', False), ('spread', True)))
            hs = block(d.name, 'sh1', 16) if g == 16 else None
            h = p3.games(hs) if hs and (hs / 'summary.json').is_file() else {}
            out['%s_nat1_g%02d' % (d.name, g)] = dict(wins=w, vs_G=p3.pair(G1, x, keys), vs_g22=p3.pair(g22, x, keys), vs_base=p3.pair(bb, x, sorted(set(x) & set(bb))) if bb else None, wilson95=[lo, hi], sh1_wins=sum(v['won'] for v in h.values()), sh1_vs_G=p3.pair(Gh, h, sorted(h)) if h else None)
            L.append('| %s | g%02d | %d（%.1f%%，%.1f–%.1f） | %s | %s | %s | %s | %s |' % (d.name, g, w, 100 * w / max(1, len(x)), 100 * lo, 100 * hi, cl, f(p3.pair(G1, x, keys)), f(p3.pair(g22, x, keys)),
                     f(out['%s_nat1_g%02d' % (d.name, g)]['vs_base']) if bb else '—', ('%d；%s' % (out['%s_nat1_g%02d' % (d.name, g)]['sh1_wins'], f(out['%s_nat1_g%02d' % (d.name, g)]['sh1_vs_G']))) if h else '—'))
    L.append(''); (PARTS / 'l13_protoss.md').write_text('\n'.join(L) + '\n'); (PARTS / 'l13_protoss.json').write_text(json.dumps(out, indent=1) + '\n'); print('\n'.join(L)); return 0


def zerg():
    exp = {}; inc = {}
    dev = json.loads((TZ / 'manifests/z_dev12.json').read_text())['episodes']
    for i, ep in enumerate(dev):
        split, idx = ('z_dev', i) if i < 300 else ('z_dev2', i - 300)
        for tab, store in (('z_v1_clean_fm48', exp), ('incumbent', inc)):
            p = TZ / 'runs' / split / tab / ('%04d' % idx) / 'result.json'
            if p.is_file():
                r = json.loads(p.read_text()); store[ep['sc2_seed']] = dict(won=r['outcome'] == 'win', compact=r['compact'], bane='Baneling' in r['init_roster'])
    cam = p3.games(L12R / 'zerg_cam_bc/eval_g00') if (L12R / 'zerg_cam_bc/eval_g00/summary.json').is_file() else {}
    L = ['# 虫族：z_dev12 600 局四点爬升（g00 zerg_cam_bc 319 → L-12 g12 → g18 → g24 → g30 → g36）', '',
         '| 臂 | 检查点 | 600 局胜（Wilson 95% CI） | 集中·无爆虫 / 集中·有爆虫 / 分散·无爆虫 / 分散·有爆虫（胜局） | 对热启动 319：救/丢/净/p | 对 L-12 g12：救/丢/净/p | 对现役 371：救/丢/净/p | 对 BEST_Z_EXPERT 401：救/丢/净/p |', '|---|---|---|---|---|---|---|---|']
    out = {}
    for d in sorted(ROOT.glob('z_ctde_strong_s*')):
        seed = d.name.rsplit('_s', 1)[1]; prev = p3.games(L12R / ('m_ctde_native_s%s' % seed) / 'eval_g12') if (L12R / ('m_ctde_native_s%s' % seed) / 'eval_g12/summary.json').is_file() else {}
        for g in (12, 18, 24, 30, 36):
            b = block(d.name, 'z_dev12', g)
            if not (b / 'summary.json').is_file():
                continue
            x = p3.games(b); keys = sorted(x); w = sum(v['won'] for v in x.values()); lo, hi = p3.wilson(w, len(x))
            cl = ' / '.join(str(sum(v['won'] for s, v in x.items() if s in exp and exp[s]['compact'] == c and exp[s]['bane'] == bn)) for c, bn in ((True, False), (True, True), (False, False), (False, True)))
            out['%s_g%02d' % (d.name, g)] = dict(wins=w, vs_cam=p3.pair(cam, x, keys) if cam else None, vs_g12=p3.pair(prev, x, keys) if prev else None, vs_inc=p3.pair(inc, x, keys), vs_exp=p3.pair(exp, x, keys), wilson95=[lo, hi])
            L.append('| %s | g%02d | %d（%.1f%%，%.1f–%.1f） | %s | %s | %s | %s | %s |' % (d.name, g, w, 100 * w / max(1, len(x)), 100 * lo, 100 * hi, cl, f(out['%s_g%02d' % (d.name, g)]['vs_cam']), f(out['%s_g%02d' % (d.name, g)]['vs_g12']) if prev else '—', f(out['%s_g%02d' % (d.name, g)]['vs_inc']), f(out['%s_g%02d' % (d.name, g)]['vs_exp'])))
    L += ['', '## 逐代诊断（每代四个 epoch 的均值）', '', '| 臂 | 代 | 采样胜局 / 400 | approx_kl | 逐单位裁剪率 | 策略熵 | ctde_explained_variance | 实际 native 系数 | native_reward_abs_mean_per_ep | 采样秒 / 训练秒 | 告警 |', '|---|---:|---:|---:|---:|---:|---:|---:|---:|---|---|']
    for d in sorted(ROOT.glob('*_s*')):
        if not (d / 'curve.jsonl').is_file():
            continue
        for row in map(json.loads, (d / 'curve.jsonl').read_text().splitlines()):
            m = row['means']; g = lambda k: '—' if m.get(k) is None else '%.4g' % m[k]   # noqa: E731
            L.append('| %s | g%02d | %d | %s | %s | %s | %s | %s | %s | %s / %s | %s |' % (d.name, row['gen'], row['wins'], g('approx_kl'), g('per_unit_clip_fraction'), g('entropy'), g('ctde_explained_variance'), g('native_reward_coef'), g('native_reward_abs_mean_per_ep'), row.get('sample_s'), row.get('train_s'), '；'.join(row.get('warnings') or []) or '—'))
    L.append(''); (PARTS / 'l13_zerg.md').write_text('\n'.join(L) + '\n'); (PARTS / 'l13_zerg.json').write_text(json.dumps(out, indent=1) + '\n'); print('\n'.join(L)); return 0


def done(arm, name, g):
    return (ROOT / arm / ('eval_%s_g%02d' % (name, g)) / 'summary.json').is_file()


def gate(n):
    el = round((time.time() - T0) / 3600, 3); rec = dict(gate=n, elapsed_h=el)
    need = ['p_g22_ctde_nat_s101', 'p_g22_obs_sparse_s101', 'z_ctde_strong_s101'] if n == 1 else ['p_g22_%s_s202' % best_p()]
    ok = {a: done(a, 'nat1', 16) if a.startswith('p_') else done(a, 'z_dev12', 36) for a in need}
    rec['complete'] = ok
    if not all(ok.values()):
        rec['skipped'] = 'stage not complete'
    else:
        plan = json.loads(PLAN.read_text()); names = {s['name'] for s in plan}
        at = next(i for i, s in enumerate(plan) if s['name'] == 'gate%d' % n) + 1
        new = []
        if n == 1:
            w = {a: p3.games(block(a, 'nat1', 16)) for a in need[:2]}
            wins = {a: sum(v['won'] for v in w[a].values()) for a in need[:2]}
            best = max(need[:2], key=lambda a: wins[a]); rec.update(protoss_g16=wins, best_protoss=best, zerg_g36=sum(v['won'] for v in p3.games(block('z_ctde_strong_s101', 'z_dev12', 36)).values()))
            (STATE / 'best_protoss.json').write_text(json.dumps(dict(arm=best)) + '\n')
            if el < 4.5 and wins[best] > 900:
                new = ['a_%s_s202' % best.replace('_s101', ''), 'gate2']; rec['decision'] = 'protoss seed 202 (g16 > 900 and %.2f h < 4.5 h)' % el
            elif el < 4.5 and rec['zerg_g36'] > 371:
                new = ['a_z_ctde_strong_s202']; rec['decision'] = 'zerg seed 202 (g36 > 371 and %.2f h < 4.5 h)' % el
            else:
                rec['decision'] = 'nothing triggered'
        else:
            z = sum(v['won'] for v in p3.games(block('z_ctde_strong_s101', 'z_dev12', 36)).values())
            if el < 4.6 and z > 371:
                new = ['a_z_ctde_strong_s202']; rec['decision'] = 'zerg seed 202 (g36 > 371 and %.2f h < 4.6 h)' % el
            else:
                rec['decision'] = 'nothing triggered (zerg g36 %d, %.2f h)' % (z, el)
        specs = {'a_p_g22_ctde_nat_s202': 'p_g22_ctde_nat_s202', 'a_p_g22_obs_sparse_s202': 'p_g22_obs_sparse_s202', 'a_z_ctde_strong_s202': 'z_ctde_strong_s202', 'gate2': None}
        ins = [dict(name=x, cmd=['{SC2PY}', 'scripts/l13_arms.py', '--arm', specs[x]], sc2=True, gpu=True, timeout_min=170, on_fail='continue') if specs[x] else dict(name='gate2', cmd=['{SC2PY}', 'scripts/l13_tables.py', 'gate', '2'], on_fail='continue', after_stop=True) for x in new if x not in names]
        plan[at:at] = ins; PLAN.write_text(json.dumps(plan, indent=1, ensure_ascii=False) + '\n'); rec['inserted'] = [s['name'] for s in ins]
    (STATE / ('gate%d.json' % n)).write_text(json.dumps(rec, indent=1) + '\n'); print(json.dumps(rec)); return 0


def best_p():
    p = STATE / 'best_protoss.json'
    return json.loads(p.read_text())['arm'][2:].replace('_s101', '') if p.is_file() else 'ctde_nat'


if __name__ == '__main__':
    c = sys.argv[1]
    sys.exit(protoss() if c == 'protoss' else zerg() if c == 'zerg' else gate(int(sys.argv[2])))
