"""Work order #L-15: read-only verification, checkpoint picking, the paired statistics and the final report.

  l15_wrapup.py baseline   hashes of everything that must not change -> l15_state/baseline.json
  l15_wrapup.py lock       BASELINE_LOCK.json / DELIVERY_C1.json / repos / patches / 66 protected sources -> l15_state/lock_check.json
  l15_wrapup.py panels     the 5 frozen panels exist and validate -> l15_state/panels_frozen.json
  l15_wrapup.py smoke      did the MAPPO 2K smoke return? -> l15_state/SMOKE_OK (else SMOKE_FAIL + the traceback)
  l15_wrapup.py pick       largest-step MAPPO checkpoint -> l15_state/mappo_ckpt.txt (+ MAPPO_OK)
  l15_wrapup.py final      paired checks, report, summary, final safety check

Writes only inside l15_state/ and runs/l15_protoss_v2_s101/. Nothing under paper_coev/ (its run directory is only read),
baselines/*.py, BASELINE_LOCK.json, repos/, patches/ or artifacts/ is ever written.
"""
import hashlib
import json
import math
import os
import re
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path('/home/ubuntu/yunpan/RSI-STAR')
BASE = ROOT / 'baselines'
STATE = BASE / 'scripts/l15_state'
RUNS = BASE / 'runs/l15_protoss_v2_s101'
LOGS = RUNS / 'logs'
COEV = ROOT / 'paper_coev'
RUNDIR = COEV / 'runs/v2_protoss_400k_s101'
EDIR = RUNS / 'panel_evals'
QMIX_CKPT = BASE / 'runs/l14_protoss_400k_s101/qmix_s101/models/qmix_101/300558'
T0 = int(os.environ.get('L15_T0', 0))
TAG = b'L15_TAG=l15_20261210'
PANELS = dict(dev_200=200, test_in_dist_200=200, test_ood_spawn_120=120, test_ood_roster_120=120, test_ood_scale_6v6_100=100)
OFFICIAL = ('test_in_dist_200', 'test_ood_spawn_120', 'test_ood_roster_120')
OFFICIAL_METHODS = ('qmix_s101_300k', 'mappo_s101_400k')
BICO = ('llm_only', 'llm_prior_bc', 'r0_p0_k0')
PAIR_PANEL, PAIR_METHODS = 'test_in_dist_200', ('qmix_s101_300k', 'mappo_s101_400k', 'llm_only', 'llm_prior_bc', 'r0_p0_k0')
SCRATCH = {'runs', '.cache', '.tmp', '__pycache__'}
NET_IMPORT = re.compile(r'^\s*(?:import|from)\s+(requests|openai|anthropic|google|aiohttp|httpx|urllib\.request|urllib\.error|http\.client|socket|websocket|websocket_client)\b', re.M)
HAND = STATE / 'hand_notes.md'


def sha(path):
    h = hashlib.sha256()
    with open(path, 'rb') as f:
        for chunk in iter(lambda: f.read(1 << 20), b''):
            h.update(chunk)
    return h.hexdigest()


def load(path):
    return json.loads(Path(path).read_text()) if Path(path).is_file() else None


def free(path):
    st = os.statvfs(path)
    return st.f_bavail * st.f_frsize


def wilson(wins, n, z=1.959963984540054):
    """Wilson score interval, recomputed here so that the stored ci95 of every result can be cross-checked."""
    if not n:
        return None
    p, z2 = wins / n, z * z
    centre, half = p + z2 / (2 * n), z * math.sqrt(p * (1 - p) / n + z2 / (4 * n * n))
    return [(centre - half) / (1 + z2 / n), (centre + half) / (1 + z2 / n)]


def lock_state():
    """HEAD and patch hashes of every repository against BASELINE_LOCK.json (read-only)."""
    out = {}
    for name, rec in (load(BASE / 'BASELINE_LOCK.json') or {}).items():
        repo = BASE / 'repos' / name
        head = subprocess.run(['git', '-C', str(repo), 'rev-parse', 'HEAD'], capture_output=True, text=True).stdout.strip() if repo.is_dir() else None
        want = rec.get('commit_oid')
        patches = {Path(p['path']).name: sha(BASE / p['path']) == p['sha256'] for p in rec.get('patches', []) if (BASE / p['path']).is_file()}
        out[name] = dict(head=head, expected=want, head_ok=head is not None and head.startswith(want), patches_ok=all(patches.values()) if patches else None)
    return out


def protected_changed():
    rec = load(ROOT / 'artifacts/protoss95_glm_20261125/rl_v4/g11_logs/protected_sources.json')['after']
    rec = rec.get('protected', rec)
    return sorted(n for n, h in rec.items() if not (ROOT / n).is_file() or sha(ROOT / n) != h), len(rec)


def watched():
    """Regular files whose content must not change: the top level of paper_coev/ and of baselines/, and baselines/patches/."""
    files = {}
    for folder, pattern in ((COEV, '*'), (BASE, '*'), (BASE / 'patches', '**/*')):
        for path in sorted(folder.glob(pattern)):
            if path.is_file() and not path.is_symlink() and (pattern != '*' or path.suffix in ('.py', '.sh', '.md', '.json')):
                files[str(path.relative_to(ROOT))] = sha(path)
    return files


def coev_files():
    """Existing files under paper_coev/ outside run directories and caches (the run directory of this order is new)."""
    out = []
    for path in sorted(COEV.iterdir()):
        if path.is_file():
            out.append(str(path.relative_to(COEV)))
        elif path.is_dir() and path.name not in SCRATCH:
            out += sorted(str(p.relative_to(COEV)) for p in path.rglob('*') if p.is_file() and not set(p.relative_to(path).parts) & SCRATCH)
    return out


def read_ok(path):
    try:
        return path.read_bytes()
    except OSError:
        return b''


def is_sc2(name):
    try:
        return os.readlink('/proc/%s/exe' % name).endswith('/SC2_x64')
    except OSError:
        return False


def processes():
    out = []
    for name in os.listdir('/proc'):
        if name.isdigit():
            out.append(dict(pid=int(name), sc2=is_sc2(name), mine=TAG in read_ok(Path('/proc') / name / 'environ'),
                            command=read_ok(Path('/proc') / name / 'cmdline').replace(b'\0', b' ').decode('utf-8', 'replace')))
    return out


def ps_aux_sc2():
    """The check the work order asks for: ps aux | grep SC2_x64 (the grep itself excluded)."""
    text = subprocess.run(['ps', 'aux'], capture_output=True, text=True).stdout
    # the command itself must be the SC2 executable: a shell that merely mentions the name is not an SC2 process
    return len([line for line in text.splitlines() if len(line.split(None, 10)) > 10 and line.split(None, 10)[10].split(' ')[0].endswith('SC2_x64')])


def gpu_apps():
    try:
        query = lambda text: subprocess.run(['nvidia-smi', text, '--format=csv,noheader'], capture_output=True, text=True, timeout=30).stdout   # noqa: E731
        rows = [[x.strip() for x in line.split(',')] for line in query('--query-compute-apps=pid,gpu_uuid,used_memory').splitlines() if line.strip()]
        gpu0 = next((line.split(',')[1].strip() for line in query('--query-gpu=index,uuid').splitlines() if line.split(',')[0].strip() == '0'), None)
    except (OSError, subprocess.SubprocessError):
        return None, None
    return rows, gpu0


def metric_rows(folder):
    rows = []
    path = Path(folder) / 'training_metrics.jsonl'
    if path.is_file():
        for line in path.read_text().splitlines():
            try:
                rows.append(json.loads(line))
            except ValueError:
                pass
    return rows


def official_run(name):
    """One upstream training run: recorded steps, native test curve, checkpoints."""
    folder = RUNS / name
    rows, series = metric_rows(folder), {}
    for r in rows:
        series.setdefault(r.get('key'), []).append([r.get('env_steps'), r.get('value')])
    steps = [r['env_steps'] for r in rows if isinstance(r.get('env_steps'), int)]
    stat = [x[0] for x in series.get('return_mean', []) if x[0] is not None]
    test = [x[0] for x in series.get('test_battle_won_mean', []) if x[0] is not None]
    models = folder / 'models'
    return dict(name=name, exit=load(folder / 'training_exit.json'), wall_clock_sec=(load(folder / 'training_exit.json') or {}).get('wall_clock_sec'), metrics_rows=len(rows),
                last_step=max(steps, default=None), last_stat_step=max(stat, default=None), t_max=(load(folder / 'configuration.json') or {}).get('t_max'),
                test_interval=(load(folder / 'configuration.json') or {}).get('test_interval'), last_test_step=max(test, default=None),
                test_battle_won_mean=series.get('test_battle_won_mean', []),
                checkpoints=sorted((int(p.name) for p in models.glob('*/*') if p.is_dir() and p.name.isdigit() and (p / 'agent.th').is_file()), reverse=True) if models.is_dir() else [],
                models=sorted(str(p) for p in models.rglob('*') if p.is_file()) if models.is_dir() else [],
                nan_keys=sorted(k for k, v in series.items() if any(isinstance(x[1], float) and x[1] != x[1] for x in v)))


def result_path(method, panel):
    return EDIR / ('%s__%s.json' % (panel, method)) if method in OFFICIAL_METHODS else RUNDIR / 'evals' / ('%s__%s.json' % (panel, method))


def eval_result(path):
    r = load(path)
    if not r:
        return None
    eps = r.get('episodes', [])
    bucket = lambda group: {k: [v.get('wins', v.get('w')), v.get('n')] for k, v in (group or {}).items()}   # noqa: E731
    return dict(path=str(path), n=r.get('n'), wins=r.get('wins'), win_rate=r.get('win_rate'), ci95=r.get('ci95'), wilson95=wilson(r.get('wins', 0), r.get('n', 0)),
                mean_return=r.get('mean_return'), mean_len=r.get('mean_len'), wall_clock_sec=r.get('wall_clock_sec'), panel_sha256=r.get('panel_sha256'),
                episode_env_steps=sum(int(e.get('ep_len', 0)) for e in eps), hashed=sum(1 for e in eps if re.fullmatch('[0-9a-f]{64}', str(e.get('initial_state_hash', '')))),
                strict_restart=sum(1 for e in eps if e.get('strict_restart')), by_regime=bucket(r.get('by_regime')), by_rare=bucket(r.get('by_rare')), by_melee=bucket(r.get('by_melee')))


def paired(panel, methods):
    """Phase 4: paper_coev.protocol.assert_paired / paired_stats between every pair of methods on one frozen panel."""
    res = {m: load(result_path(m, panel)) for m in methods}
    out = dict(panel=panel, present=[m for m in methods if res[m]], missing=[m for m in methods if not res[m]], methods={}, pairs=[])
    try:
        sys.path.insert(0, str(ROOT))
        from paper_coev.protocol import paired_stats
    except ImportError as error:
        out['error'] = 'paper_coev.protocol import failed: %s' % error
        return out
    for m, r in res.items():
        if r:
            eps = r['episodes']
            out['methods'][m] = dict(wins=r['wins'], n=r['n'], win_rate=r['win_rate'], ci95=r['ci95'], wilson95=wilson(r['wins'], r['n']), episode_keys=sorted(eps[0]) if eps else [],
                                     hashed=sum(1 for e in eps if re.fullmatch('[0-9a-f]{64}', str(e.get('initial_state_hash', '')))), strict_restart=sum(1 for e in eps if e.get('strict_restart')))
    for i, a in enumerate(methods):
        for b in methods[i + 1:]:
            if not (res[a] and res[b]):
                continue
            left, right = res[a].get('episodes') or [], res[b].get('episodes') or []
            rec = dict(a=a, b=b, n_a=len(left), n_b=len(right), hash_match=sum(1 for x, y in zip(left, right) if x.get('case_id') == y.get('case_id') and x.get('seed') == y.get('seed')
                                                                                            and x.get('initial_state_hash') == y.get('initial_state_hash')))
            try:
                stats = paired_stats(res[a], res[b])            # assert_paired first, then the exact McNemar test
                rec.update(paired=True, wins_a=stats.get('wins_a'), wins_b=stats.get('wins_b'), saved=stats.get('saved'), lost=stats.get('lost'), net=stats.get('net'), p_value=stats.get('p_value'))
            except (ValueError, AssertionError, KeyError) as error:
                rec.update(paired=False, error='%s: %s' % (type(error).__name__, str(error)[:200]))
            out['pairs'].append(rec)
    out['all_paired'] = not out['missing'] and len(out['pairs']) == len(methods) * (len(methods) - 1) // 2 and all(p['paired'] and p['n_a'] == p['n_b'] for p in out['pairs'])
    out['hash_total'] = min((out['methods'][m]['hashed'] for m in out['methods']), default=0)
    out['hash_n'] = min((out['methods'][m]['n'] for m in out['methods']), default=0)
    return out


def card_digest(card, stale):
    if not card:
        return None
    bucket = lambda group: {k: [v.get('w', v.get('wins')), v.get('n'), v.get('wr')] for k, v in (group or {}).items()}   # noqa: E731
    return dict(card_type=card.get('card_type'), round_id=card.get('round_id'), base_skill_id=card.get('base_skill_id'), card_sha256=card.get('card_sha256'), char_len=card.get('char_len'),
                stale_char_len=(stale or {}).get('char_len'), stale_sha256=(stale or {}).get('card_sha256'), qd_summary=card.get('qd_summary'),
                current_planner_dev=dict(dev_wins=(card.get('current_planner_dev') or {}).get('dev_wins'), dev_n=(card.get('current_planner_dev') or {}).get('dev_n'),
                                         dev_wr=(card.get('current_planner_dev') or {}).get('dev_wr'), by_regime=bucket((card.get('current_planner_dev') or {}).get('by_regime'))),
                skills={name: dict(dev_wins=s.get('dev_wins'), dev_n=s.get('dev_n'), dev_wr=s.get('dev_wr'), ci95=s.get('ci95'), contract_tag=s.get('contract_tag'), bd=s.get('bd'),
                                    by_regime=bucket(s.get('by_regime')), by_rare=bucket(s.get('by_rare')), by_melee=bucket(s.get('by_melee')))
                        for name, s in (card.get('skills') or {}).items()})


def round0():
    state = load(RUNDIR / 'coev_state.json') or {}
    out = dict(state_present=bool(state))
    if state:
        meta = ((state.get('skills') or {}).get('S0_base') or {}).get('train_meta') or {}
        bc = state.get('bc_info') or {}
        out.update(total_budget=state.get('total_budget'), demo_steps=state.get('demo_steps'), bicoskill_steps_used=state.get('bicoskill_steps_used'),
                   s0_env_steps_trained=meta.get('env_steps_trained'), rounds_completed=state.get('rounds_completed'), qd_round0=state.get('qd_round0'),
                   bc_info={k: v for k, v in bc.items() if not isinstance(v, (list, dict))}, s0_train_meta={k: v for k, v in meta.items() if not isinstance(v, (list, dict))})
    out['evals'] = {m: {p: eval_result(RUNDIR / 'evals' / ('%s__%s.json' % (p, m))) for p in ('dev_200', 'test_in_dist_200')} for m in BICO + ('S0_base',)}
    out['card'] = card_digest(load(RUNDIR / 'cards/card_r0_grounded.json'), load(RUNDIR / 'cards/card_r0_stale.json'))
    bundles = RUNDIR / 'prompt_bundles'
    out['bundles'] = [dict(path=str(p), bytes=p.stat().st_size, sha256=sha(p)) for p in sorted(bundles.rglob('*round0*')) if p.is_file()] if bundles.is_dir() else []
    out['bundle_info'] = (state.get('prompt_bundles') or {}).get('round0')
    out['deliverables'] = {n: (RUNDIR / n).exists() for n in ('coev_state.json', 'cards/card_r0_grounded.json', 'cards/card_r0_stale.json')}
    out['deliverables']['prompt_bundle_round0_{grounded,stale}.json（上游写在 prompt_bundles/ 下，不是工单写的 prompt_bundles/round0/ 目录）'] = bool(out['bundles'])
    return out


def api_evidence():
    """api_calls = 0: no step process holds an LLM key (the driver strips them) and no tool of this work order imports a network client."""
    files = sorted(COEV.glob('*.py')) + sorted(COEV.glob('*.sh')) + [BASE / n for n in ('eval_official_on_panel.py', 'launch_baseline.py', 'common.py', 'ood_benchmark.py')]
    hits = ['%s:%d' % (str(p.relative_to(ROOT)), i + 1) for p in files for i, line in enumerate(p.read_text(errors='replace').splitlines()) if NET_IMPORT.search(line)]
    return dict(files_scanned=len(files), network_client_imports=hits, note='l15_driver.py step_env removes *_API_KEY and *TOKEN* from every step environment')


def safety():
    base = load(STATE / 'baseline.json') or {}
    procs = processes()
    is_mine = lambda p: p['mine'] and 'zcode/cli/exec' not in p['command'] and p['pid'] != os.getpid() and (   # noqa: E731  this work order's own processes only
        p['sc2'] or any(k in p['command'] for k in ('l15_', 'launch_baseline.py', 'eval_official_on_panel.py', 'paper_coev', 'check_env.py')))
    rows, gpu0 = gpu_apps()
    now = watched()
    changed = sorted(k for k in base.get('files', {}) if k not in now or now[k] != base['files'][k])
    new = sorted(set(now) - set(base.get('files', {})))
    existed = set(base.get('coev_files', []))
    coev_new = sorted(f for f in coev_files() if f not in existed)
    frozen = load(STATE / 'panels_frozen.json') or {}
    panels_changed = sorted(n for n, rec in (frozen.get('panels') or {}).items() if not (RUNDIR / 'panels' / (n + '.json')).is_file() or sha(RUNDIR / 'panels' / (n + '.json')) != rec.get('file_sha256'))
    c1 = load(COEV / 'DELIVERY_C1.json') or {}
    changed66, checked66 = protected_changed()
    out = dict(
        sc2_proc=sum(1 for p in procs if p['sc2']), sc2_ps_aux=ps_aux_sc2(),
        gpu_compute_processes=None if rows is None else len(rows), gpu0_compute_processes=None if rows is None else len([r for r in rows if len(r) > 1 and r[1] == gpu0]),
        watchdog=sum(1 for p in procs if 'l15_watchdog.py' in p['command'] and 'zcode/cli/exec' not in p['command']),
        residual=[p['pid'] for p in procs if is_mine(p)],
        lock_sha256=sha(BASE / 'BASELINE_LOCK.json'), lock_unchanged=sha(BASE / 'BASELINE_LOCK.json') == base.get('lock_sha256'),
        lock_equals_c1=sha(BASE / 'BASELINE_LOCK.json') == (c1.get('untouched_baselines_core', {}).get('baselines/BASELINE_LOCK.json') or {}).get('sha256'),
        c1_sha256=sha(COEV / 'DELIVERY_C1.json'), c1_unchanged=sha(COEV / 'DELIVERY_C1.json') == base.get('c1_sha256'),
        c1_deliverables=dict(checked=len(c1.get('deliverables', {})) + len(c1.get('untouched_baselines_core', {})),
                             mismatch=[n for n, rec in c1.get('deliverables', {}).items() if not Path(rec['path']).is_file() or sha(Path(rec['path'])) != rec['sha256']]
                             + [n for n, rec in c1.get('untouched_baselines_core', {}).items() if not (ROOT / n).is_file() or sha(ROOT / n) != rec['sha256']]),
        repos=lock_state(), protected_66=dict(checked=checked66, changed=changed66), watched_files=dict(count=len(base.get('files', {})), changed=changed, new=new),
        paper_coev_new_files_outside_run_dir=coev_new, qmix_weights_unchanged=QMIX_CKPT.is_dir() and {p.name: sha(p) for p in QMIX_CKPT.iterdir() if p.is_file()} == base.get('qmix_ckpt'),
        panels_changed_since_freeze=panels_changed, api_calls=api_evidence(),
        root_free_gb=round(free('/') / 2**30, 2), data_free_gb=round(free('/home/ubuntu/yunpan') / 2**30, 1))
    out['repos_ok'] = all(v['head_ok'] and v['patches_ok'] is not False for v in out['repos'].values())
    out['content_ok'] = (out['lock_unchanged'] and out['lock_equals_c1'] and out['c1_unchanged'] and not out['c1_deliverables']['mismatch'] and out['repos_ok'] and not changed66
                         and not changed and not new and not coev_new and out['qmix_weights_unchanged'] and not panels_changed and not out['api_calls']['network_client_imports'])
    out['processes_ok'] = out['sc2_proc'] == 0 and out['sc2_ps_aux'] == 0 and out['gpu0_compute_processes'] == 0 and out['watchdog'] == 0 and not out['residual']
    out['ok'] = out['content_ok'] and out['processes_ok']
    return out


def fmt(r):
    return '—' if not r else '%d/%d = %.1f%% [%.1f–%.1f]' % (r['wins'], r['n'], 100 * r['win_rate'], 100 * r['ci95'][0], 100 * r['ci95'][1]) if r.get('ci95') else '%d/%d' % (r['wins'], r['n'])


def yn(value):
    return '是' if value else '**否**'


def final(strict=True):
    """strict: the closing chain's run (watchdog and driver must be gone); the driver's own run passes --allow-running."""
    now = time.time()
    RUNS.mkdir(parents=True, exist_ok=True)
    ck = (STATE / 'mappo_ckpt.txt').read_text().strip() if (STATE / 'mappo_ckpt.txt').is_file() else ''
    runs = [r for r in (official_run(n) for n in ('_smoke_mappo_2k', 'mappo_s101_405k')) if (RUNS / r['name']).is_dir()]
    main = next((r for r in runs if r['name'] == 'mappo_s101_405k'), None)
    labels = dict(qmix_s101_300k='官方 QMIX（L-14，300558）', mappo_s101_400k='官方 MAPPO（%s 步）' % Path(ck).name if ck else '官方 MAPPO（未评估）',
                  llm_only='LLM-Only', llm_prior_bc='Shared LLM-Prior BC', r0_p0_k0='BiCoSkill r0 (P0, K0)', S0_base='S0_base 单策略')
    official = {m: {p: eval_result(result_path(m, p)) for p in OFFICIAL} for m in OFFICIAL_METHODS}
    r0 = round0()
    bico = {m: {p: eval_result(result_path(m, p)) for p in ('dev_200', 'test_in_dist_200')} for m in BICO}
    pair = paired(PAIR_PANEL, PAIR_METHODS)
    cross = {p: paired(p, OFFICIAL_METHODS) for p in OFFICIAL[1:]}
    safe = safety()
    frozen = load(STATE / 'panels_frozen.json') or {}
    order = [s['name'] for s in load(BASE / 'scripts/l15_plan.json') or []]
    marks = {p.stem: load(p) for p in sorted((STATE / 'steps').glob('*.json'))}
    steps = [dict(name=n, **{k: (marks.get(n) or {}).get(k) for k in ('status', 'exit', 'seconds', 'reason')}) for n in order + sorted(set(marks) - set(order))]
    incidents = [json.loads(l) for l in (STATE / 'INCIDENTS.jsonl').read_text().splitlines() if l.strip()] if (STATE / 'INCIDENTS.jsonl').is_file() else []
    driver_notes = [l for l in (LOGS / 'l15_driver.log').read_text().splitlines() if 'left behind' in l or 'exceeded' in l] if (LOGS / 'l15_driver.log').is_file() else []
    ci_gap = max([abs(x - y) for group in list(official.values()) + list(bico.values()) for r in group.values() if r and r['ci95'] and r['wilson95'] for x, y in zip(r['ci95'], r['wilson95'])] or [0.])
    summary = dict(time=time.strftime('%F %T'), elapsed_h=round((now - T0) / 3600, 3),
                   panels=dict(ok=frozen.get('ok'), manifest_sha256=frozen.get('manifest_sha256'), panels=frozen.get('panels')),
                   official_training=runs, official_panel_evals=official, round0=r0, bicoskill_panel_evals=bico, paired_test_in_dist_200=pair, paired_official_ood=cross,
                   wilson_ci_max_abs_diff=ci_gap, checkpoints=dict(qmix=str(QMIX_CKPT), mappo=ck or None), safety=safe, steps=steps,
                   incidents=[dict(kind=i.get('kind'), time=i.get('time'), detail=str(i.get('detail'))[:300]) for i in incidents],
                   note='面板评估均为冻结面板、逐局 RequestRestartGame、确定性策略；paired 的 p 值为两两精确 McNemar（双侧）。')
    (RUNS / 'l15_summary.json').write_text(json.dumps(summary, indent=1, ensure_ascii=False) + '\n')

    L = ['# 工单 #L-15 汇总报告：神族 5v5 标准面板冻结 + 官方 QMIX / MAPPO 同台配对评估 + BiCoSkill V2 Round 0', '',
         '生成：%s，运行时长 %.2f 小时。输出根 `%s`。' % (time.strftime('%F %T'), summary['elapsed_h'], RUNS), '',
         '## 1. 结论', '',
         '- 冻结面板：%s（manifest `%s`）。' % ('5 个面板齐全且通过 validate_panel' if frozen.get('ok') else '**未通过，见第 2 节**', RUNDIR / 'panels/manifest.json'),
         '- test_in_dist_200 严格配对：%s。' % ('5 支结果全部通过 assert_paired，initial_state_hash %d/%d 一致' % (pair['hash_total'], pair['hash_n']) if pair.get('all_paired')
                                             else '**未全部通过**：缺 %s；详见第 6 节' % (', '.join(pair['missing']) or '无')),
         '- 官方 MAPPO 405K：%s。' % ('训练循环正常返回，评估 %s 步权重' % Path(ck).name if ck else ('2K 冒烟未通过，405K 未启动（traceback 见 `mappo_smoke_upstream_traceback.txt`）' if (STATE / 'SMOKE_FAIL').is_file() else '未完成')),
         '- BiCoSkill V2 Round 0：%s。' % ('完成，消耗 %s / %s 预算口径' % ('{:,}'.format(r0.get('bicoskill_steps_used') or 0), '{:,}'.format(r0.get('total_budget') or 0)) if r0['state_present'] else '**未产出 coev_state.json**'),
         '- 终局安全核查：%s。' % ('全部通过（第 7 节）' if safe['ok'] else '**有未通过项，见第 7 节**'), '']
    L += [(HAND.read_text().rstrip() + '\n')] if HAND.is_file() else []
    L += ['', '## 2. 冻结面板（`paper_coev/runs/v2_protoss_400k_s101/panels/`）', '',
          '| 面板 | 局数 | regime | study | suite | 兵数 | 首局 seed | case 集 sha256（前 12 位） | 文件 sha256（前 12 位） |', '|---|---:|---|---|---|---:|---:|---|---|']
    for name, rec in (frozen.get('panels') or {}).items():
        L.append('| %s | %s | %s | %s | %s | %s | %s | %s | %s |' % (name, rec.get('n'), rec.get('race'), rec.get('study'), rec.get('suite'), rec.get('n_agents'), rec.get('seed'), (rec.get('sha256') or '')[:12], (rec.get('file_sha256') or '')[:12]))
    L += ['', '冻结后文件变化：%d。' % len(safe['panels_changed_since_freeze']), '', '## 3. 冻结面板胜率（Wilson 95% CI；逐局 RequestRestartGame，确定性策略）', '',
          '| 方法 | dev_200 | test_in_dist_200 | test_ood_spawn_120 | test_ood_roster_120 | test_ood_scale_6v6_100 |', '|---|---|---|---|---|---|']
    for m in PAIR_METHODS + ('S0_base',):
        if m == 'S0_base':                                   # only its dev evaluation exists; (P0, K0) is the same policy on test
            cells = [(r0['evals'].get('S0_base') or {}).get('dev_200'), None, None, None, None]
        else:
            cells = [(bico.get(m) or {}).get('dev_200'), (bico.get(m) or {}).get('test_in_dist_200') if m in BICO else (official.get(m) or {}).get('test_in_dist_200'),
                     (official.get(m) or {}).get('test_ood_spawn_120'), (official.get(m) or {}).get('test_ood_roster_120'), None]
        L.append('| %s | %s |' % (labels[m], ' | '.join(fmt(c) for c in cells)))
    L += ['', '官方 MAPPO 只在 3 个 5v5 面板上评估（按工单）；QMIX 固定输入维度，不跑 6v6；BiCoSkill Round 0 只评估 dev_200 与 test_in_dist_200。', '',
          '## 4. 官方训练运行（`baselines/launch_baseline.py`，seed 101，GPU 0）', '',
          '| 运行 | 算法 | 状态 | 训练循环返回 | 环境步（学习器指标末次；对局统计末次） | 墙钟（分） | 指标行数 | NaN 指标 | checkpoint 步数 |', '|---|---|---|---|---|---:|---:|---|---|']
    for r in runs:
        L.append('| %s | MAPPO | %s | %s | %s | %s | %d | %s | %s |' % (r['name'], '完成' if r['exit'] else '未完成（无 training_exit.json）', (r['exit'] or {}).get('status', '—'),
                 '%s（%s）' % (r['last_step'], r['last_stat_step']) if r['last_step'] is not None else '—', '%.1f' % (r['wall_clock_sec'] / 60) if r['wall_clock_sec'] else '—',
                 r['metrics_rows'], r['nan_keys'] or '无', r['checkpoints'] or '无'))
    for r in runs:
        if r['exit'] and r['t_max'] and r['last_step'] and r['last_step'] < r['t_max']:
            L += ['', '环境步口径（%s）：`t_max = %s`，上游循环按 t_env 越过 t_max 才结束，训练循环正常返回即实际消耗的真实环境步**超过 %s**；终值上游未落盘，最后落盘的学习器指标在 %s 步。' % (r['name'], r['t_max'], r['t_max'], r['last_step'])]
    if main and main['test_battle_won_mean']:
        L += ['', 'mappo_s101_405k 训练期原生 test_battle_won_mean（每 100K 步，仅作诊断）：', '', '| 环境步 | test_battle_won_mean |', '|---:|---:|']
        L += ['| %s | %.4f |' % (t, v) for t, v in main['test_battle_won_mean']]
    L += ['', '评估所用权重：', '- QMIX：`%s`' % QMIX_CKPT, '- MAPPO：`%s`' % (ck or '（未评估）'), '',
          '## 5. BiCoSkill V2 Round 0（Entity-CTDE，`paper_coev/runs/v2_protoss_400k_s101/`）', '']
    if r0['state_present']:
        budget = ['{:,}'.format(r0.get(k) or 0) for k in ('total_budget', 'demo_steps', 's0_env_steps_trained', 'bicoskill_steps_used')]
        L += ['预算口径 %s：LLM 先验示范 %s 步 + S0_base PPO %s 步 = BiCoSkill 实际消耗 **%s 步**（coev_state.json 的 bicoskill_steps_used）。' % tuple(budget), '',
              'BC 蒸馏：%s。' % json.dumps(r0.get('bc_info'), ensure_ascii=False), '', 'QD 指标：%s。' % json.dumps(r0.get('qd_round0'), ensure_ascii=False)]
    L += ['', '| 方法 | dev_200 | test_in_dist_200 |', '|---|---|---|']
    for m in BICO + ('S0_base',):
        L.append('| %s | %s | %s |' % (labels[m], fmt((r0['evals'][m] or {}).get('dev_200')) if r0['evals'][m] else '—', fmt((r0['evals'][m] or {}).get('test_in_dist_200')) if r0['evals'][m] else '—'))
    card = r0['card']
    if card:
        L += ['', '能力卡 `cards/card_r0_grounded.json`：%s，round %s，基础技能 %s，%s 字符（stale 版 %s 字符），card_sha256 `%s`。' % (card['card_type'], card['round_id'], card['base_skill_id'], card['char_len'], card['stale_char_len'], card['card_sha256']), '',
              '| 技能 | dev 胜局 | dev 胜率 | Wilson 95% CI | 分桶（胜局/局数） |', '|---|---|---:|---|---|']
        for name, s in card['skills'].items():
            buckets = ['%s：%s/%s' % (k, v[0], v[1]) for group in ('by_regime', 'by_rare', 'by_melee') for k, v in s[group].items()]
            L.append('| %s | %s/%s | %s | %s | %s |' % (name, s['dev_wins'], s['dev_n'], '—' if s['dev_wr'] is None else '%.1f%%' % (100 * s['dev_wr']), '—' if not s['ci95'] else '%.1f–%.1f%%' % (100 * s['ci95'][0], 100 * s['ci95'][1]), '；'.join(buckets) or '—'))
        L += ['', '当前规划器 P0 在 dev 上的分桶：%s。' % '；'.join('%s %s/%s' % (k, v[0], v[1]) for k, v in card['current_planner_dev']['by_regime'].items()), '',
              'Round-0 产物：%s。' % '、'.join('%s%s' % (n, '' if ok else '（**缺**）') for n, ok in r0['deliverables'].items()), '',
              '| prompt bundle（`prompt_bundles/`） | 字节 | sha256（前 16 位） |', '|---|---:|---|']
        L += ['| `%s` | %d | %s |' % (Path(b['path']).name, b['bytes'], b['sha256'][:16]) for b in r0['bundles']] or ['| （无） | | |']
        if r0.get('bundle_info'):
            L += ['', 'bundle 对齐（coev_state.json）：grounded %s 字符，stale %s 字符，char_ratio %s，compact_ratio %s。' % (r0['bundle_info'].get('grounded_chars'), r0['bundle_info'].get('stale_chars'), r0['bundle_info'].get('char_ratio'), r0['bundle_info'].get('compact_ratio'))]
    L += ['', '## 6. 严格配对校验（test_in_dist_200）', '',
          '| 方法 | 胜局 | 胜率 | Wilson 95% CI（文件内） | Wilson 95% CI（本脚本复算） | 带 64 位 initial_state_hash 的局数 | strict_restart 局数 |', '|---|---|---:|---|---|---:|---:|']
    for m in PAIR_METHODS:
        r = pair['methods'].get(m)
        L.append('| %s | %s |' % (labels[m], '—' if not r else '%d/%d | %.1f%% | %.1f–%.1f%% | %.1f–%.1f%% | %d | %d' % (r['wins'], r['n'], 100 * r['win_rate'], 100 * r['ci95'][0], 100 * r['ci95'][1], 100 * r['wilson95'][0], 100 * r['wilson95'][1], r['hashed'], r['strict_restart'])))
    L += ['', '| 配对（A 对 B） | hash 一致 | B 赢 A 输 | B 输 A 赢 | 净差 | 精确 McNemar p（双侧） |', '|---|---:|---:|---:|---:|---:|']
    for p in pair['pairs']:
        L.append('| %s 对 %s | %d/%d | %s | %s | %s | %s |' % (labels[p['a']], labels[p['b']], p['hash_match'], p['n_a'], p.get('saved', '—'), p.get('lost', '—'), '%+d' % p['net'] if p.get('paired') else '—',
                                                        ('%.4g' % p['p_value']) if p.get('paired') else 'assert_paired 报错：%s' % p.get('error')))
    L += ['', '官方 QMIX 对 MAPPO 在两个 OOD 面板上的同法配对：'] + [
        '- %s：hash 一致 %d/%d，%s' % (panel, p['hash_match'], p['n_a'], ('净差 %+d，p = %.4g' % (p['net'], p['p_value'])) if p.get('paired') else 'assert_paired 报错：%s' % p.get('error'))
        for panel, rec in cross.items() for p in rec['pairs']] + ['']
    L += ['', 'Wilson 区间复算与结果文件内 ci95 的最大绝对差：%.2e%s。' % (ci_gap, '（差异来自文件内 ci95 只保留 4 位小数）' if ci_gap < 1e-4 else ' **（超出四舍五入范围，请核对）**'), '', '## 7. 终局安全核查回执', '',
          '| 项 | 结果 |', '|---|---|',
          '| SC2_x64 进程（`ps aux \\| grep SC2_x64`） | %d（/proc exe 口径 %d） |' % (safe['sc2_ps_aux'], safe['sc2_proc']),
          '| GPU 计算进程 | 全机 %s，GPU 0 上 %s |' % (safe['gpu_compute_processes'], safe['gpu0_compute_processes']),
          '| 看门狗进程 | %d |' % safe['watchdog'], '| 本工单残留进程（不含本汇总脚本） | %d%s |' % (len(safe['residual']), '' if not safe['residual'] else '：%s' % safe['residual']),
          '| BASELINE_LOCK.json 哈希相对开工未变，且等于 DELIVERY_C1.json 登记值 | %s / %s |' % (yn(safe['lock_unchanged']), yn(safe['lock_equals_c1'])),
          '| DELIVERY_C1.json 哈希相对开工未变 | %s |' % yn(safe['c1_unchanged']),
          '| DELIVERY_C1.json 登记的 %d 个文件（交付文件 + 未改动的 baselines 核心）sha256 | %s%s |' % (safe['c1_deliverables']['checked'], '全部一致' if not safe['c1_deliverables']['mismatch'] else '**不一致：%s**' % safe['c1_deliverables']['mismatch'], ''),
          '| 各仓库 HEAD / patch 哈希对照 BASELINE_LOCK.json | %s |' % ('全部一致' if safe['repos_ok'] else '**不一致：%s**' % {k: v for k, v in safe['repos'].items() if not (v['head_ok'] and v['patches_ok'] is not False)}),
          '| 66 个受保护源码 SHA-256 | %d 个，变化 %d%s |' % (safe['protected_66']['checked'], len(safe['protected_66']['changed']), '' if not safe['protected_66']['changed'] else '：%s' % safe['protected_66']['changed']),
          '| paper_coev/ 顶层与 baselines/ 顶层既有脚本、patches/ 相对开工 | %d 个文件，变化 %d%s，新增 %d%s |' % (safe['watched_files']['count'], len(safe['watched_files']['changed']), '' if not safe['watched_files']['changed'] else '：%s' % safe['watched_files']['changed'],
                                                                                                            len(safe['watched_files']['new']), '' if not safe['watched_files']['new'] else '：%s' % safe['watched_files']['new']),
          '| paper_coev/ 下本轮 run 目录之外的新文件 | %d%s |' % (len(safe['paper_coev_new_files_outside_run_dir']), '' if not safe['paper_coev_new_files_outside_run_dir'] else '：%s' % safe['paper_coev_new_files_outside_run_dir']),
          '| L-14 QMIX 300558 权重 SHA-256 相对开工 | %s |' % yn(safe['qmix_weights_unchanged']),
          '| 5 个冻结面板文件 SHA-256 相对冻结时 | %s |' % ('尚未冻结' if not frozen else '全部未变' if not safe['panels_changed_since_freeze'] else '**变了：%s**' % safe['panels_changed_since_freeze']),
          '| api_calls | 0（驱动不向任何步骤进程传递 API key / token；本工单用到的 %d 个脚本中没有网络客户端 import：%s） |' % (safe['api_calls']['files_scanned'], safe['api_calls']['network_client_imports'] or '无'),
          '| 根盘 / 可用 | %.2f GB（熔断线 1.5 GB） |' % safe['root_free_gb'], '| 数据盘可用 | %.1f GB（熔断线 30 GB） |' % safe['data_free_gb'],
          '| 驱动回收的本工单遗留 SC2 / 超时步骤 | %d%s |' % (len(driver_notes), '' if not driver_notes else '：%s' % [d.split(' ', 2)[2][:90] for d in driver_notes]), '']
    L += ['看门狗事件（`scripts/l15_state/INCIDENTS.jsonl`）：%d 条。' % len(incidents)] + ['- %s %s：%s' % (i['time'], i['kind'], i['detail'][:200]) for i in incidents] + ['']
    L += ['## 8. 驱动步骤', '', '| 步骤 | 状态 | 用时 | 备注 |', '|---|---|---:|---|']
    L += ['| %s | %s | %s | %s |' % (s['name'], s['status'] or 'pending', ('%.0f s' % s['seconds']) if s.get('seconds') is not None else '—', str(s.get('reason') or '').replace('|', '/')) for s in steps]
    text = '\n'.join(L) + '\n'
    (RUNS / 'l15_report.md').write_text(text)
    (STATE / 'l15_final_check.md').write_text(text[text.index('## 7. 终局安全核查回执'):text.index('## 8. 驱动步骤')])
    quiet = safe['sc2_proc'] == 0 and safe['sc2_ps_aux'] == 0 and safe['gpu0_compute_processes'] == 0
    print(json.dumps(dict(safety_ok=safe['ok'], content_ok=safe['content_ok'], sc2=safe['sc2_proc'], gpu0=safe['gpu0_compute_processes'], watchdog=safe['watchdog'], residual=safe['residual'], paired_all=pair.get('all_paired'),
                          panels=frozen.get('ok'), mappo_ckpt=ck or None, round0=r0['state_present']), ensure_ascii=False))
    return 0 if safe['ok'] or (not strict and safe['content_ok'] and quiet) else 1


def baseline():
    changed, checked = protected_changed()
    st = dict(time=time.strftime('%F %T'), lock_sha256=sha(BASE / 'BASELINE_LOCK.json'), c1_sha256=sha(COEV / 'DELIVERY_C1.json'), files=watched(), coev_files=coev_files(), repos=lock_state(),
              protected=dict(checked=checked, changed=changed), qmix_ckpt={p.name: sha(p) for p in sorted(QMIX_CKPT.iterdir()) if p.is_file()} if QMIX_CKPT.is_dir() else {},
              root_free_bytes=free('/'), data_free_bytes=free('/home/ubuntu/yunpan'))
    (STATE / 'baseline.json').write_text(json.dumps(st, indent=1, ensure_ascii=False) + '\n')
    print(json.dumps(dict(files=len(st['files']), coev_files=len(st['coev_files']), protected=st['protected'], qmix_ckpt=sorted(st['qmix_ckpt']),
                          repos={k: [v['head_ok'], v['patches_ok']] for k, v in st['repos'].items()})))
    return 0


def lock():
    base, c1 = load(STATE / 'baseline.json') or {}, load(COEV / 'DELIVERY_C1.json') or {}
    core, patch = c1.get('untouched_baselines_core', {}), c1.get('mappo_cuda_patch', {})
    out = dict(time=time.strftime('%F %T'), status=c1.get('status'))
    out['lock'] = dict(actual=sha(BASE / 'BASELINE_LOCK.json'), c1_core=core.get('baselines/BASELINE_LOCK.json', {}).get('sha256'), c1_mappo_patch=patch.get('baseline_lock_sha256'), at_start=base.get('lock_sha256'))
    out['lock_ok'] = None not in out['lock'].values() and len(set(out['lock'].values())) == 1
    out['c1'] = dict(actual=sha(COEV / 'DELIVERY_C1.json'), at_start=base.get('c1_sha256'), deliverables_checked=len(c1.get('deliverables', {})) + len(core))
    out['c1']['mismatch'] = [n for n, rec in c1.get('deliverables', {}).items() if not Path(rec['path']).is_file() or sha(Path(rec['path'])) != rec['sha256'] or Path(rec['path']).stat().st_size != rec['bytes']]
    out['c1']['mismatch'] += [n for n, rec in core.items() if not (ROOT / n).is_file() or sha(ROOT / n) != rec['sha256']]
    out['mappo_patch'] = dict(actual=sha(patch['patch_file']) if patch.get('patch_file') and Path(patch['patch_file']).is_file() else None, expected=patch.get('patch_sha256'))
    out['mappo_patch_ok'] = out['mappo_patch']['actual'] is not None and out['mappo_patch']['actual'] == out['mappo_patch']['expected']
    out['repos'] = lock_state()
    out['repos_ok'] = all(v['head_ok'] and v['patches_ok'] is not False for v in out['repos'].values())
    out['protected_changed'], out['protected_checked'] = protected_changed()
    out['ok'] = out['lock_ok'] and out['c1']['actual'] == out['c1']['at_start'] and not out['c1']['mismatch'] and out['mappo_patch_ok'] and out['repos_ok'] and not out['protected_changed']
    (STATE / 'lock_check.json').write_text(json.dumps(out, indent=1, ensure_ascii=False) + '\n')
    print(json.dumps(dict(ok=out['ok'], lock_ok=out['lock_ok'], c1_unchanged=out['c1']['actual'] == out['c1']['at_start'], c1_files_checked=out['c1']['deliverables_checked'], c1_mismatch=out['c1']['mismatch'],
                          mappo_patch_ok=out['mappo_patch_ok'], repos_ok=out['repos_ok'], protected=dict(checked=out['protected_checked'], changed=out['protected_changed']), status=out['status']), ensure_ascii=False))
    return 0 if out['ok'] else 1


def panels():
    sys.path.insert(0, str(ROOT))
    from paper_coev.protocol import validate_panel
    manifest = load(RUNDIR / 'panels/manifest.json') or {}
    out = {}
    for name, expected in PANELS.items():
        path = RUNDIR / 'panels' / (name + '.json')
        rec = dict(exists=path.is_file(), expected_n=expected)
        if path.is_file():
            panel = json.loads(path.read_text())
            validate_panel(panel)
            first = panel['cases'][0]
            rec.update(valid=True, n=len(panel['cases']), sha256=panel['sha256'], file_sha256=sha(path), manifest_sha256=(manifest.get('panels', {}).get(name) or {}).get('sha256'),
                       race=first['race'], study=first['study'], suite=first['suite'], seed=first.get('seed'), n_agents=len(first['reset_config']['team_gen']['ally_team']))
        out[name] = rec
    ok = bool(manifest) and all(r.get('valid') and r['sha256'] == r['manifest_sha256'] and r['n'] == r['expected_n'] for r in out.values())
    (STATE / 'panels_frozen.json').write_text(json.dumps(dict(time=time.strftime('%F %T'), ok=ok, manifest_sha256=sha(RUNDIR / 'panels/manifest.json') if manifest else None, panels=out), indent=1) + '\n')
    print(json.dumps(dict(ok=ok, panels={k: [r.get('n'), r.get('race'), r.get('study'), r.get('suite'), r.get('n_agents'), r.get('seed'), (r.get('sha256') or '')[:12]] for k, r in out.items()})))
    return 0 if ok else 1


def smoke():
    folder = RUNS / '_smoke_mappo_2k'
    rows, ex = metric_rows(folder), load(folder / 'training_exit.json')
    ok = bool(ex and ex.get('status') == 'training_loop_returned' and rows)
    if ok:
        (STATE / 'SMOKE_OK').write_text(json.dumps(dict(time=time.strftime('%F %T'), wall_clock_sec=ex.get('wall_clock_sec'), last_step=max(r['env_steps'] for r in rows))) + '\n')
    else:
        src = LOGS / 'steps/p2_smoke_mappo.log'
        lines = src.read_text(errors='replace').splitlines() if src.is_file() else []
        start = next((i for i, line in enumerate(lines) if line.startswith('Traceback')), max(0, len(lines) - 40))
        (RUNS / 'mappo_smoke_upstream_traceback.txt').write_text('\n'.join(lines[start:]) + '\n')
        (STATE / 'SMOKE_FAIL').write_text('training_exit.json: %s; metrics rows: %d; traceback: %s\n' % (json.dumps(ex), len(rows), RUNS / 'mappo_smoke_upstream_traceback.txt'))
    print(json.dumps(dict(smoke_ok=ok, exit=ex, metrics_rows=len(rows), last_step=max([r['env_steps'] for r in rows], default=None))))
    return 0 if ok else 1


def pick():
    folder = RUNS / 'mappo_s101_405k/models/mappo_101'
    ex = load(RUNS / 'mappo_s101_405k/training_exit.json')
    found = sorted((int(p.name) for p in folder.iterdir() if p.is_dir() and p.name.isdigit() and (p / 'agent.th').is_file()), reverse=True) if folder.is_dir() else []
    ok = bool(ex and ex.get('status') == 'training_loop_returned' and found)
    if ok:
        chosen = (folder / str(found[0])).resolve()
        (STATE / 'mappo_ckpt.txt').write_text(str(chosen) + '\n')
        (STATE / 'MAPPO_OK').write_text(json.dumps(dict(time=time.strftime('%F %T'), step=found[0], checkpoints=found, wall_clock_sec=ex.get('wall_clock_sec'))) + '\n')
    else:
        (STATE / 'MAPPO_FAIL').write_text('training_exit.json: %s; checkpoints: %s\n' % (json.dumps(ex), found))
    print(json.dumps(dict(pick_ok=ok, step=found[0] if found else None, checkpoints=found, exit=ex)))
    return 0 if ok else 1


if __name__ == '__main__':
    command = sys.argv[1] if len(sys.argv) > 1 else 'final'
    if command == 'final':
        sys.exit(final(strict='--allow-running' not in sys.argv[2:]))
    sys.exit(dict(baseline=baseline, lock=lock, panels=panels, smoke=smoke, pick=pick)[command]())
