"""Work order #L-13: read-only baseline at the start, the game ledger, and the wrap-up safety check.

  l13_wrapup.py baseline   hashes and stat snapshots -> l13_state/baseline.json (run first; never opens a panel)
  l13_wrapup.py ledger     result.json files under rl_v4/runs/l13_push -> l13_state/l13_ledger.md
  l13_wrapup.py            processes, GPU, disks, frozen sources, receipts, sealed panels -> l13_state/l13_final_check.md

Read-only SHA-256 checks, as the work order asks (no test entry point is ever run): the 66 protected sources against
rl_v4/g11_logs/protected_sources.json, the 35 files of the G-9 receipt against DELIVERY_G11.json, and the two older
receipts against the hashes G-9 recorded. The validation and sealed panels (z_val, t_val, z_formal_1..3, t_formal_1..3,
sh2, big1..3) are never opened by this script: only their size / mtime / ctime are compared with the baseline.
"""
import hashlib
import json
import os
import subprocess
import sys
import time
from pathlib import Path

TZ = Path('/home/ubuntu/yunpan/RSI-STAR/artifacts/tz90_20261129')
RS = TZ.parents[1]
S = RS / 'artifacts/protoss95_glm_20261125'
RL = S / 'rl_v4'
STATE = TZ / 'scripts/l13_state'
T0 = int(os.environ.get('L13_T0', 0))
TAG = b'L13_TAG=l13_20261208'
SEALED = [TZ / 'manifests' / ('%s.json' % n) for n in ('z_val', 't_val', 'z_formal_1', 'z_formal_2', 'z_formal_3', 't_formal_1', 't_formal_2', 't_formal_3')] + \
         [S / 'trials/manifests' / ('%s.json' % n) for n in ('sh2', 'big1', 'big2', 'big3')]
SEALED_DIRS = [p for p in (TZ / 'runs').glob('*formal*')] + [S / 'trials/games/sh2'] + [p for p in (S / 'trials/games').glob('big*')]


def sha256(path):
    digest = hashlib.sha256()
    with open(path, 'rb') as handle:
        for chunk in iter(lambda: handle.read(1 << 20), b''):
            digest.update(chunk)
    return digest.hexdigest()


def stat_state():
    """size, mtime_ns, ctime_ns of every sealed / confirm panel file: stat only, nothing is opened."""
    out = {}
    files = [p for p in SEALED if p.exists()]
    for top in SEALED_DIRS:
        if top.is_dir():
            files += [p for p in top.rglob('*') if p.is_file()]
        elif top.exists():
            files.append(top)
    for p in sorted(set(files)):
        st = p.stat()
        out[str(p)] = [st.st_size, st.st_mtime_ns, st.st_ctime_ns]
    return out


def sources():
    """(protected 66 mismatches, G-9 receipt mismatches, old receipt mismatches) by SHA-256."""
    record = json.loads((RL / 'g11_logs/protected_sources.json').read_text())['after']
    protected = [name for name, digest in record.items() if not (RS / name).is_file() or sha256(RS / name) != digest]
    receipt = json.loads((RL / 'DELIVERY_G11.json').read_text())
    files = [f['path'] for f in receipt['files'] if not (RL / f['path']).is_file() or sha256(RL / f['path']) != f['sha256']]
    old = json.loads((RL / 'g11_logs/protected_sources.json').read_text())['receipts']
    older = [name for name, rec in old.items() if sha256(RL / name) != (rec['after'] if isinstance(rec, dict) and 'after' in rec else rec)]
    return protected, files, older


def free(path):
    st = os.statvfs(path)
    return st.f_bavail * st.f_frsize


def baseline():
    STATE.mkdir(parents=True, exist_ok=True)
    protected, files, older = sources()
    base = dict(time=time.strftime('%F %T'), protected_checked=66, protected_mismatch=protected, g9_receipt_files=len(json.loads((RL / 'DELIVERY_G11.json').read_text())['files']),
                g9_receipt_mismatch=files, old_receipt_mismatch=older, sealed_stat=stat_state(),
                root_free_bytes=free('/'), data_free_bytes=free(str(RS)),
                terran_dir=sorted(p.name for p in (TZ / 'terran').iterdir()))
    (STATE / 'baseline.json').write_text(json.dumps(base, indent=1) + '\n')
    print(json.dumps(dict(protected_mismatch=protected, g9_receipt_mismatch=files, old_receipt_mismatch=older, sealed_files=len(base['sealed_stat']),
                          root_free_mb=base['root_free_bytes'] // 2**20, data_free_gb=round(base['data_free_bytes'] / 2**30, 1), terran_dir=base['terran_dir'])))
    return 0 if not (protected or files or older) else 1


def ledger():
    root = RL / 'runs/l13_push'
    rows = []
    for top in sorted(p for p in root.iterdir() if p.is_dir() and p.name not in ('_quarantine',)):
        groups = {}
        for path in top.rglob('result.json'):
            if '_quarantine' in path.parts:
                continue
            parts = path.relative_to(top).parts
            key = parts[0] if len(parts) > 1 else '.'
            groups[key] = groups.get(key, 0) + 1
        total = sum(groups.values())
        detail = '；'.join('%s %d' % kv for kv in sorted(groups.items()))
        rows.append((top.name, total, detail if len(detail) <= 260 else detail[:257] + '…'))
    total = sum(r[1] for r in rows)
    L = ['# 工单 #L-13 SC2 对局预算账本（%s）' % time.strftime('%F %T'), '', '| 输出目录（rl_v4/runs/l13_push/ 下） | 对局数 | 分项 |', '|---|---:|---|']
    L += ['| %s | %d | %s |' % r for r in rows]
    L += ['', '合计：%d 局（隔离目录里的半截对局不计）。只读复用、未新开：历史 BEST_Z_EXPERT 401/600 的记录、L-9 的爆虫审计轨迹、bc_s3_h128。' % total]
    text = '\n'.join(L) + '\n'
    (STATE / 'l13_ledger.md').write_text(text)
    print(text)
    return total


def processes():
    out = []
    for name in os.listdir('/proc'):
        if not name.isdigit():
            continue
        try:
            env = (Path('/proc') / name / 'environ').read_bytes()
            command = (Path('/proc') / name / 'cmdline').read_bytes().replace(b'\0', b' ').decode('utf-8', 'replace').strip()
            executable = os.readlink('/proc/%s/exe' % name)
        except OSError:
            continue
        if command:
            out.append(dict(pid=int(name), command=command, executable=executable, mine=TAG in env))
    return out


def tagged(pid):
    path = Path('/proc/%d/environ' % pid)
    return path.is_file() and TAG in path.read_bytes()


def final_check():
    now = time.time()
    procs = processes()
    harness = lambda p: any(k in p['command'] for k in ('zcode/cli/exec', 'l13_wrapup.py', 'l13_driver.py', 'l13_closer.py'))   # noqa: E731
    sc2 = [p for p in procs if p['executable'].endswith('/SC2_x64')]
    sc2_mine = [p['pid'] for p in sc2 if p['mine']]
    mine = [p for p in procs if p['mine'] and not harness(p)]
    watchdog = [p for p in mine if 'l13_watchdog.py' in p['command']]
    study = [p for p in procs if 'python' in Path(p['executable']).name and not harness(p) and 'l13_watchdog.py' not in p['command']
             and any(k in p['command'] for k in ('rl_v3', 'rl_v4', 'zerg_rl', 'l13_', 'run_eval', 'option_rollout'))]
    try:
        gpu = subprocess.run(['nvidia-smi', '--query-compute-apps=pid,used_memory', '--format=csv,noheader'], capture_output=True, text=True, timeout=30).stdout.strip()
    except (OSError, subprocess.SubprocessError):
        gpu = 'unknown'
    gpu_pids = [int(line.split(',')[0]) for line in gpu.splitlines() if line.split(',')[0].strip().isdigit()] if gpu != 'unknown' else []
    gpu_mine = [pid for pid in gpu_pids if tagged(pid)]
    protected, files, older = sources()
    base = json.loads((STATE / 'baseline.json').read_text()) if (STATE / 'baseline.json').is_file() else {}
    now_stat = stat_state()
    sealed_changed = sorted(k for k, v in base.get('sealed_stat', {}).items() if now_stat.get(k) != v)
    sealed_new = sorted(set(now_stat) - set(base.get('sealed_stat', {})))
    frozen, terran_new = [], []
    for root, prefix in ((S / 'rl_v3', 'protoss95_glm_20261125/rl_v3'), (S / 'trials', 'protoss95_glm_20261125/trials'), (TZ / 'zerg_rl', 'tz90_20261129/zerg_rl'),
                         (TZ / 'zerg', 'tz90_20261129/zerg'), (TZ / 'terran', 'tz90_20261129/terran'), (TZ / 'manifests', 'tz90_20261129/manifests')):
        for path in root.rglob('*'):
            try:
                if path.is_symlink() or not path.is_file() or path.stat().st_mtime < T0:
                    continue
            except OSError:
                continue
            relative = prefix + '/' + str(path.relative_to(root))
            if '_quarantine' not in path.parts and '__pycache__' not in path.parts and not relative.startswith((
                    'protoss95_glm_20261125/rl_v3/runs/', 'tz90_20261129/zerg_rl/runs/', 'protoss95_glm_20261125/trials/logs/l13_')):
                (terran_new if relative.startswith('tz90_20261129/terran/') else frozen).append(relative)
    known_new = ['tz90_20261129/manifests/z_bc_train_bane.json', 'tz90_20261129/manifests/z_ppo_train_bane.json', 'tz90_20261129/manifests/z_dev12.json']
    frozen_unexpected = [f for f in frozen if f not in known_new]
    root0, data0 = base.get('root_free_bytes', 0), base.get('data_free_bytes', 0)
    root1, data1 = free('/'), free(str(RS))
    L = ['# 工单 #L-13 终局安全核查回执（%s，运行时长 %d 小时 %d 分）' % (time.strftime('%F %T'), (now - T0) // 3600, (now - T0) % 3600 // 60), '',
         '| 项 | 结果 |', '|---|---|',
         '| SC2 进程 | 全机 %d，其中本工单 %d |' % (len(sc2), len(sc2_mine)),
         '| GPU 计算/训练进程 | %s |' % ('未知（nvidia-smi 不可用）' if gpu == 'unknown' else '全机 %d，其中本工单 %d' % (len(gpu_pids), len(gpu_mine))),
         '| 看门狗进程 | %d%s |' % (len(watchdog), '' if not watchdog else '（驱动器仍在收尾时属正常：驱动器退出后收尾链写入 FINISHED，看门狗随即自行退出）'),
         '| 本工单其余进程 | %d |' % len([p for p in mine if 'l13_watchdog.py' not in p['command']]),
         '| 命令行含 rl_v3 / rl_v4 / zerg_rl / l13_ / option_rollout 的 Python 进程 | 全机 %d，其中本工单 %d |' % (len(study), len([p for p in study if p['mine']])),
         '| 66 个受保护源码 SHA-256（对照 g11_logs/protected_sources.json）全部未变 | %s%s |' % ('是' if not protected else '否', '' if not protected else '：变了 %s' % protected),
         '| G-11 回执（DELIVERY_G11.json）登记的 %s 个文件 SHA-256 未变 | %s%s |' % (base.get('g9_receipt_files', len(json.loads((RL / 'DELIVERY_G11.json').read_text())['files'])), '是' if not files else '否', '' if not files else '：变了 %s' % files),
         '| G-7 / G-8 / G-9 原回执未变（对照 g11_logs/protected_sources.json 记录的哈希） | %s%s |' % ('是' if not older else '否', '' if not older else '：变了 %s' % older),
         '| 确认与封存面板（z_val、t_val、z_formal_1..3、t_formal_1..3、sh2、big1..3）：文件大小 / 修改时间 / 状态变更时间相对基线 | %d 个文件，变化 %d，新增 %d（本工单脚本从不打开它们，只做 stat） |' % (len(now_stat), len(sealed_changed), len(sealed_new)),
         '| 冻结区（rl_v3、trials、zerg_rl、zerg、manifests）自开工以来被修改的既有文件（排除本工单输出与新增的 3 个清单） | %d%s |' % (len(frozen_unexpected), '' if not frozen_unexpected else '：%s' % frozen_unexpected[:8]),
         '| terran/ 下自开工以来新增或修改的文件（工单预告 GPT 并行新增 t_v3.py，非本工单所为） | %d%s |' % (len(terran_new), '' if not terran_new else '：%s' % terran_new[:8]),
         '| 根盘 / 可用 | %.2f GB（基线 %.2f GB，熔断线 1.5 GB） |' % (root1 / 2**30, root0 / 2**30),
         '| 数据盘 /home/ubuntu/yunpan 可用 | %.1f GB（基线 %.1f GB，熔断线 30 GB） |' % (data1 / 2**30, data0 / 2**30)]
    beyond = sum(1 for p in (RL / 'runs/l13_push').rglob('[0-9][0-9][0-9][0-9][0-9]_[0-9][0-9][0-9]/result.json') if 'nat1' in str(p) and int(p.parent.name[:5]) >= 1000)
    L.append('| nat1 留出集 nat1[1000:2000]：本工单在 nat1 上落盘的 position ≥ 1000 的对局数 | %d |' % beyond)
    L.append('')
    text = '\n'.join(L) + '\n'
    (STATE / 'l13_final_check.md').write_text(text)
    beyond
    print(text)
    clean = (not sc2_mine and gpu != 'unknown' and not gpu_mine and (not watchdog or not (STATE / 'DRIVER_DONE').exists())
             and not [p for p in mine if 'l13_watchdog.py' not in p['command']] and not protected and not files and not older
             and not sealed_changed and not sealed_new and not frozen_unexpected)
    return 0 if clean and not beyond else 1


if __name__ == '__main__':
    if len(sys.argv) > 1 and sys.argv[1] == 'baseline':
        sys.exit(baseline())
    if len(sys.argv) > 1 and sys.argv[1] == 'ledger':
        ledger()
        sys.exit(0)
    sys.exit(final_check())
