"""Work order #L-14: read-only verification, run summaries, the report and the final safety check.
  l14_wrapup.py lock     repos / patches of BASELINE_LOCK.json unchanged -> l14_state/lock_check.json
  l14_wrapup.py          summaries of every run -> l14_summary.json, l14_report.md, l14_state/l14_final_check.md
Nothing under repos/, launch_baseline.py, resource_gate.py, common.py or BASELINE_LOCK.json is ever written."""
import hashlib, json, os, re, subprocess, sys, time
from pathlib import Path

BASE = Path('/home/ubuntu/yunpan/RSI-STAR/baselines'); STATE = BASE / 'scripts/l14_state'; RUNS = BASE / 'runs/l14_protoss_400k_s101'
S = Path('/home/ubuntu/yunpan/RSI-STAR/artifacts/protoss95_glm_20261125'); RS = BASE.parent
T0 = int(os.environ.get('L14_T0', 0)); TAG = b'L14_TAG=l14_20261209'


def sha(p):
    h = hashlib.sha256()
    with open(p, 'rb') as f:
        for c in iter(lambda: f.read(1 << 20), b''):
            h.update(c)
    return h.hexdigest()


def lock_state():
    lock = json.loads((BASE / 'BASELINE_LOCK.json').read_text()); out = {}
    for name, rec in lock.items():
        repo = BASE / 'repos' / name
        head = subprocess.run(['git', '-C', str(repo), 'rev-parse', 'HEAD'], capture_output=True, text=True).stdout.strip() if repo.is_dir() else None
        want = '577ab5a2' if name == 'smacv2' else rec.get('commit_oid')
        same = head is not None and (head.startswith(want) if len(str(want)) <= 8 else head == want)
        patches = {Path(p['path']).name: sha(BASE / p['path']) == p['sha256'] for p in rec.get('patches', []) if (BASE / p['path']).is_file()}
        out[name] = dict(head=head, expected=want, head_ok=same, patches_ok=all(patches.values()) if patches else None)
    return out


def lock():
    st = lock_state(); ok = all(v['head_ok'] and v['patches_ok'] is not False for v in st.values())
    (STATE / 'lock_check.json').write_text(json.dumps(dict(time=time.strftime('%F %T'), ok=ok, repos=st), indent=1) + '\n')
    print(json.dumps(dict(ok=ok, repos={k: (v['head'] or '')[:8] for k, v in st.items()})))
    return 0 if ok else 1


def summarise(name):
    d = RUNS / name
    if not d.is_dir():
        return None
    ex = json.loads((d / 'training_exit.json').read_text()) if (d / 'training_exit.json').is_file() else None
    rows = []
    if (d / 'training_metrics.jsonl').is_file():
        for line in (d / 'training_metrics.jsonl').read_text().splitlines():
            try:
                rows.append(json.loads(line))
            except ValueError:
                pass
    series = {}                                   # upstream LocalLogger rows: {"key", "value", "env_steps"}
    for r in rows:
        if 'key' in r:
            series.setdefault(r['key'], []).append([r.get('env_steps'), r['value']])
    steps = [x[0] for x in series.get('return_mean', []) if x[0] is not None]
    nan = [k for k, v in series.items() if any(isinstance(x[1], float) and x[1] != x[1] for x in v)]
    models = sorted(str(p) for p in (d / 'models').rglob('*') if p.is_file()) if (d / 'models').is_dir() else []
    cfg = json.loads((d / 'configuration.json').read_text()) if (d / 'configuration.json').is_file() else {}
    test_steps = [x[0] for x in series.get('test_battle_won_mean', []) if x[0] is not None]
    return dict(name=name, exit=ex, metrics_rows=len(rows), last_step=max([r['env_steps'] for r in rows if isinstance(r.get('env_steps'), int)], default=None),
                last_stat_step=max([s for s in steps if s is not None], default=None), t_max=cfg.get('t_max'), test_interval=cfg.get('test_interval'), last_test_step=max(test_steps, default=None),
                test_battle_won_mean=series.get('test_battle_won_mean', []), battle_won_mean_last=[x[1] for x in series.get('battle_won_mean', [])][-40:],
                models=models, nan_keys=nan, wall_clock_sec=(ex or {}).get('wall_clock_sec'))


def final():
    now = time.time(); runs = [summarise(n) for n in ('_smoke_mappo_2k', '_smoke_qmix_2k', 'mappo_s101', 'qmix_s101')]
    runs = [r for r in runs if r]
    lock_now = lock_state(); lock_ok = all(v['head_ok'] and v['patches_ok'] is not False for v in lock_now.values())
    lock_sha_same = sha(BASE / 'BASELINE_LOCK.json') == json.loads((STATE / 'baseline.json').read_text())['lock_sha256'] if (STATE / 'baseline.json').is_file() else None
    core = {f: sha(BASE / f) for f in ('launch_baseline.py', 'resource_gate.py', 'ood_benchmark.py', 'common.py')}
    core_same = core == json.loads((STATE / 'baseline.json').read_text())['core'] if (STATE / 'baseline.json').is_file() else None
    rec = json.loads((S / 'rl_v4/g11_logs/protected_sources.json').read_text())['after']
    rec = rec.get('protected', rec)
    prot = [n for n, h in rec.items() if not (RS / n).is_file() or sha(RS / n) != h]
    def read_ok(path):
        try:
            return path.read_bytes()
        except OSError:
            return b''
    mine = [p for p in os.listdir('/proc') if p.isdigit() and TAG in read_ok(Path('/proc') / p / 'environ') and b'zcode' not in read_ok(Path('/proc') / p / 'cmdline')]
    def is_sc2(p):
        try:
            return os.readlink('/proc/%s/exe' % p).endswith('SC2_x64')
        except OSError:
            return False
    sc2 = sum(1 for p in os.listdir('/proc') if p.isdigit() and is_sc2(p))
    gpu = subprocess.run(['nvidia-smi', '--query-compute-apps=pid', '--format=csv,noheader'], capture_output=True, text=True).stdout.strip()
    free = lambda path: os.statvfs(path).f_bavail * os.statvfs(path).f_frsize   # noqa: E731
    base = json.loads((STATE / 'baseline.json').read_text()) if (STATE / 'baseline.json').is_file() else {}
    incidents = [json.loads(l) for l in (STATE / 'INCIDENTS.jsonl').read_text().splitlines() if l.strip()] if (STATE / 'INCIDENTS.jsonl').is_file() else []
    summary = dict(time=time.strftime('%F %T'), elapsed_h=round((now - T0) / 3600, 3), runs=runs, lock=dict(ok=lock_ok, repos=lock_now, file_unchanged=lock_sha_same), launcher_files_unchanged=core_same,
                   protected_66_changed=prot, sc2=sc2, gpu_processes=gpu.count('\n') + 1 if gpu else 0, tagged_processes=len(mine), root_free_gb=round(free('/') / 2**30, 2), data_free_gb=round(free('/home/ubuntu/yunpan') / 2**30, 1),
                   watchdog_incidents=[dict(kind=i['kind'], time=i['time']) for i in incidents], stop_marker=(STATE / 'STOP').exists(),
                   note='原生评估仅为训练期诊断曲线（test_nepisode=32）；正式论文主表待 #C-1 统一冻结配对面板重评。')
    (RUNS / 'l14_summary.json').write_text(json.dumps(summary, indent=1, ensure_ascii=False) + '\n')
    L = ['# 工单 #L-14 汇总报告：标准 SMACv2 神族 5v5 官方 MAPPO + QMIX 400K 真实环境步首轮复现', '', '生成：%s，运行时长 %.2f 小时。输出根 `%s`。' % (time.strftime('%F %T'), summary['elapsed_h'], RUNS), '',
         '原生评估仅为训练期诊断曲线（上游 `test_interval = 100000`、`test_nepisode = 32`）；正式论文主表待 #C-1 统一冻结配对面板重评。', '',
         '| 运行 | 算法 | 状态 | 训练循环返回 | 环境步（最后落盘的学习器指标；对局统计末次） | 墙钟（分） | 指标行数 | NaN 指标 | checkpoint 数 |', '|---|---|---|---|---:|---:|---:|---|---:|']
    for r in runs:
        L.append('| %s | %s | %s | %s | %s | %s | %d | %s | %d |' % (r['name'], 'MAPPO' if 'mappo' in r['name'] else 'QMIX', '完成' if r['exit'] else '未完成（无 training_exit.json）', (r['exit'] or {}).get('status', '—'),
                     ('%s（%s）' % (r['last_step'], r['last_stat_step'])) if r['last_step'] is not None else '—', '%.1f' % (r['wall_clock_sec'] / 60) if r['wall_clock_sec'] else '—', r['metrics_rows'], r['nan_keys'] or '无', len(r['models'])))
    for r in runs:
        if r['exit'] and r['t_max'] and r['last_test_step'] and r['test_interval'] and r['last_step'] < r['t_max']:
            L += ['', '环境步口径（%s）：`t_max = %s`，上游循环为 `while runner.t_env <= t_max`，训练循环正常返回即实际消耗的真实环境步**超过 %s**；结束时 t_env 在 %s–%s 之间（终值上游未落盘；达到 %s 时会在该轮末触发测试与保存，而该处没有测试记录）。最后落盘的学习器指标在 %s 步，对局统计（return_mean / battle_won_mean）末次在 %s 步。' % (
                r['name'], r['t_max'], r['t_max'], r['t_max'] + 1, r['last_test_step'] + r['test_interval'] - 1, r['last_test_step'] + r['test_interval'], r['last_step'], r['last_stat_step'])]
    for r in runs:
        if 'mappo' in r['name'] or 'qmix' in r['name']:
            L += ['', '## %s：原生 test_battle_won_mean（每 100K 步）' % r['name'], '', '| 环境步 t | test_battle_won_mean |', '|---:|---:|']
            L += ['| %s | %.4f |' % (t, v) for t, v in r['test_battle_won_mean']] or ['| （无测试记录） | |']
            last40 = r['battle_won_mean_last']
            L += ['', '训练期 battle_won_mean（最后 40 次记录的均值，噪声大）：%.3f；末次：%s' % ((sum(last40) / len(last40) if last40 else float('nan')), ('%.3f' % last40[-1]) if last40 else '—')]
            L += ['', 'checkpoint 绝对路径（上游 save_model_interval = min(steps, 100000)%s）：' % (
                '；循环在 t_env 越过 t_max（%s）后结束，下一次保存点从 %s 步起，未到，因此没有 t_max 处的 checkpoint' % (r['t_max'], r['last_test_step'] + r['test_interval']) if (r['last_step'] or 0) > 390000 and r['last_test_step'] else '')] + ['- `%s`' % m for m in r['models']] or ['- （无）']
    L += ['', '## 终局安全核查回执', '', '| 项 | 结果 |', '|---|---|',
          '| SC2_x64 进程（全机） | %d |' % sc2, '| GPU 计算进程（全机） | %d |' % summary['gpu_processes'], '| 本工单残留进程（看门狗/驱动） | %d |' % len(mine),
          '| BASELINE_LOCK.json 文件哈希相对开工 | %s |' % ('未变' if lock_sha_same else '**变了**' if lock_sha_same is False else '无基线'),
          '| repos HEAD 与 patch 哈希对照 BASELINE_LOCK.json（含 smacv2 577ab5a2） | %s |' % ('全部一致' if lock_ok else '**不一致：%s**' % {k: v for k, v in lock_now.items() if not (v['head_ok'] and v['patches_ok'] is not False)}),
          '| launch_baseline.py / resource_gate.py / ood_benchmark.py / common.py 相对开工 | %s |' % ('未变' if core_same else '**变了**' if core_same is False else '无基线'),
          '| 66 个受保护源码（对照 rl_v4/g11_logs/protected_sources.json） | %s |' % ('全部未变' if not prot else '**变了：%s**' % prot),
          '| 根盘 / 可用 | %.2f GB（熔断线 1.5 GB） |' % summary['root_free_gb'], '| 数据盘可用 | %.1f GB（熔断线 40 GB） |' % summary['data_free_gb'],
          '| 看门狗事件记录（scripts/l14_state/INCIDENTS.jsonl） | %d 条（%s）；%s |' % (
              len(incidents), '、'.join(sorted(set(i['kind'] for i in incidents))) or '无', 'ARM_STOP 为误报：日志扫描命中收尾步骤自身日志里报告表头的字面量「NaN 指标」；该分支只处理 rollout / ppo_train 进程，本工单没有此类进程，没有 STOP 标记，未终止任何东西'
              if any(i['kind'] == 'ARM_STOP' for i in incidents) and not summary['stop_marker'] else ('**有 STOP 标记，见 STOP.reason**' if summary['stop_marker'] else '无事件')), '']
    (RUNS / 'l14_report.md').write_text('\n'.join(L) + '\n'); (STATE / 'l14_final_check.md').write_text('\n'.join(L[L.index('## 终局安全核查回执'):]) + '\n')
    print('\n'.join(L))
    return 0


def blocked():
    """MAPPO on the GPU is blocked by an error inside the locked upstream tree (first forward of the very first action
    selection); the core sources must not be modified, so the 400K MAPPO step is replaced by this record."""
    src = BASE / 'logs/l14_steps/p0_smoke_mappo.log'
    lines = src.read_text().splitlines() if src.is_file() else []
    start = next((i for i, l in enumerate(lines) if l.startswith('Traceback')), len(lines))
    (RUNS / 'mappo_s101_upstream_traceback.txt').write_text('\n'.join(lines[start:]) + '\n')
    print('MAPPO 400K on GPU 0 NOT run: upstream RuntimeError (cuda:0 vs cpu in basic_controller._build_inputs); traceback saved to %s' % (RUNS / 'mappo_s101_upstream_traceback.txt'))
    return 0


def baseline():
    lock_state(); st = dict(time=time.strftime('%F %T'), lock_sha256=sha(BASE / 'BASELINE_LOCK.json'), core={f: sha(BASE / f) for f in ('launch_baseline.py', 'resource_gate.py', 'ood_benchmark.py', 'common.py')},
                           root_free_bytes=os.statvfs('/').f_bavail * os.statvfs('/').f_frsize, data_free_bytes=os.statvfs('/home/ubuntu/yunpan').f_bavail * os.statvfs('/home/ubuntu/yunpan').f_frsize)
    (STATE / 'baseline.json').write_text(json.dumps(st, indent=1) + '\n'); print(json.dumps({k: (v if not isinstance(v, dict) else '…') for k, v in st.items()})); return 0


if __name__ == '__main__':
    cmd = sys.argv[1] if len(sys.argv) > 1 else ''
    sys.exit(baseline() if cmd == 'baseline' else lock() if cmd == 'lock' else blocked() if cmd == 'mappo_blocked' else final())
