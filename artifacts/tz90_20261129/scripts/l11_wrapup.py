"""Work order #L-11: the game ledger and the wrap-up safety check (read-only SHA-256 checks, never a test entry point).

  l11_wrapup.py ledger   result.json files this work order produced -> l11_state/l11_ledger.md
  l11_wrapup.py          processes, GPU, disks, frozen sources, receipts, sealed panels -> l11_state/l11_final_check.md

The read-only checks are shared with the start-of-run verification (l11_gate_a.py): the 8 files of DELIVERY_G10.json,
the 66 protected sources and the 12 extra interface files recorded in terran/g10_logs/sources_after.json. The sealed
panels (t_formal_1..3, z_formal_1..3, z_val, sh2, big1..3) are never opened: only size / mtime / ctime are compared with
the baseline. t_val is not sealed in this work order; its manifest hash is compared with the baseline and its result
directory is listed.
"""
import json
import os
import subprocess
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import l11_common as c       # noqa: E402
import l11_gate_a as gate    # noqa: E402

TZ = c.TZ
RS = TZ.parents[1]
STATE = TZ / 'scripts/l11_state'
T0 = int(os.environ.get('L11_T0', 0))
TAG = b'L11_TAG=l11_20261208'


def ledger():
    rows = []
    for split in ('t_dev', 't_dev2', 't_val'):
        root = TZ / 'runs' / split
        if not root.is_dir():
            continue
        for folder in sorted(root.iterdir()):
            if not folder.is_dir():
                continue
            mine = folder.name.startswith('l11_') or (split == 't_val' and folder.name in ('t_v2_conf_nofm', 'incumbent'))
            if not mine:
                continue
            files = [p for p in folder.glob('[0-9][0-9][0-9][0-9]/result.json') if p.stat().st_mtime >= T0]
            if not files:
                continue
            stage = 'A' if folder.name == 'l11_off_gate' else ('D' if split == 't_val' else ('C' if folder.name.startswith(('l11_pos', 'l11_fk')) else 'B'))
            rows.append((stage, folder.name, split, len(files), sum(json.loads(p.read_text())['outcome'] == 'win' for p in files)))
    total = sum(r[3] for r in rows)
    L = ['# 工单 #L-11 SC2 对局预算账本（%s）' % time.strftime('%F %T'), '', '| 阶段 | 结果标签 | 面板 | 对局数 | 胜局 |', '|---|---|---|---:|---:|']
    L += ['| %s | %s | %s | %d | %d |' % r for r in rows]
    L += ['', '合计：%d 局。只读复用、未新开：历史 t_v2_conf_nofm（530/600）与 incumbent 的开发集记录、L-9 的 t_v2_conf_nofm 逐拍轨迹。' % total]
    text = '\n'.join(L) + '\n'
    (STATE / 'l11_ledger.md').write_text(text)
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


def free(path):
    st = os.statvfs(path)
    return st.f_bavail * st.f_frsize


def final_check():
    now = time.time()
    procs = processes()
    harness = lambda p: any(k in p['command'] for k in ('zcode/cli/exec', 'l11_wrapup.py', 'l11_driver.py', 'l11_closer.py'))   # noqa: E731
    sc2 = [p for p in procs if p['executable'].endswith('/SC2_x64')]
    sc2_mine = [p['pid'] for p in sc2 if p['mine']]
    mine = [p for p in procs if p['mine'] and not harness(p)]
    watchdog = [p for p in mine if 'l11_watchdog.py' in p['command']]
    study = [p for p in procs if 'python' in Path(p['executable']).name and not harness(p) and 'l11_watchdog.py' not in p['command']
             and any(k in p['command'] for k in ('rl_v3', 'rl_v4', 'zerg_rl', 'l11_', 'run_eval'))]
    try:
        gpu = subprocess.run(['nvidia-smi', '--query-compute-apps=pid,used_memory', '--format=csv,noheader'], capture_output=True, text=True, timeout=30).stdout.strip()
    except (OSError, subprocess.SubprocessError):
        gpu = 'unknown'
    gpu_pids = [int(line.split(',')[0]) for line in gpu.splitlines() if line.split(',')[0].strip().isdigit()] if gpu != 'unknown' else []
    g10, protected, extra, checked = gate.sources()
    base = json.loads((STATE / 'baseline.json').read_text())
    now_stat = gate.stat_state()
    sealed_changed = sorted(k for k, v in base['sealed_stat'].items() if now_stat.get(k) != v)
    sealed_new = sorted(set(now_stat) - set(base['sealed_stat']))
    val_manifest_same = gate.sha256(TZ / 'manifests/t_val.json') == base['t_val_manifest_sha256']
    frozen, terran_new, rlv4_new = [], [], []
    for root, prefix in ((TZ / 'terran', 'tz90_20261129/terran'), (TZ / 'manifests', 'tz90_20261129/manifests'), (TZ / 'zerg', 'tz90_20261129/zerg'), (TZ / 'zerg_rl', 'tz90_20261129/zerg_rl'),
                         (RS / 'artifacts/protoss95_glm_20261125/rl_v3', 'protoss95_glm_20261125/rl_v3'), (RS / 'artifacts/protoss95_glm_20261125/rl_v4', 'protoss95_glm_20261125/rl_v4')):
        for path in root.rglob('*'):
            try:
                if path.is_symlink() or not path.is_file() or path.stat().st_mtime < T0:
                    continue
            except OSError:
                continue
            relative = prefix + '/' + str(path.relative_to(root))
            if '__pycache__' not in path.parts and not relative.startswith('protoss95_glm_20261125/rl_v4/runs/'):
                (terran_new if relative.startswith('tz90_20261129/terran/') else rlv4_new if relative.startswith('protoss95_glm_20261125/rl_v4/') else frozen).append(relative)
    val_tags = sorted(p.name for p in (TZ / 'runs/t_val').iterdir() if p.is_dir()) if (TZ / 'runs/t_val').is_dir() else []
    L = ['# 工单 #L-11 终局安全核查回执（%s，运行时长 %d 小时 %d 分）' % (time.strftime('%F %T'), (now - T0) // 3600, (now - T0) % 3600 // 60), '',
         '| 项 | 结果 |', '|---|---|',
         '| SC2 进程 | 全机 %d，其中本工单 %d |' % (len(sc2), len(sc2_mine)),
         '| GPU 计算/训练进程 | %s |' % ('未知（nvidia-smi 不可用）' if gpu == 'unknown' else '全机 %d，其中本工单 %d' % (len(gpu_pids), sum(1 for pid in gpu_pids if (Path('/proc/%d/environ' % pid)).is_file() and TAG in (Path('/proc/%d/environ' % pid)).read_bytes()))),
         '| 看门狗进程 | %d%s |' % (len(watchdog), '' if not watchdog else '（驱动器仍在收尾时属正常：驱动器退出后收尾链写入 FINISHED，看门狗随即自行退出）'),
         '| 本工单其余进程 | %d |' % len([p for p in mine if 'l11_watchdog.py' not in p['command']]),
         '| 命令行含 rl_v3 / rl_v4 / zerg_rl / l11_ / run_eval 的 Python 进程 | 全机 %d，其中本工单 %d |' % (len(study), len([p for p in study if p['mine']])),
         '| `DELIVERY_G10.json` 登记的 %d 个文件 SHA-256 未变 | %s%s |' % (base['g10_receipt_files'], '是' if not g10 else '否', '' if not g10 else '：变了 %s' % g10),
         '| 66 个受保护源码 SHA-256（对照 `terran/g10_logs/sources_after.json`）全部未变 | %s%s |' % ('是' if not protected else '否', '' if not protected else '：变了 %s' % protected),
         '| G-10 登记的 %d 个额外人族/接口文件 SHA-256 未变 | %s%s |' % (base['extra_checked'], '是' if not extra else '否', '' if not extra else '：变了 %s' % extra),
         '| 封存面板 t_formal_1..3 / z_formal_1..3 / z_val / sh2 / big1..3：文件大小 / 修改时间 / 状态变更时间相对基线 | %d 个文件，变化 %d，新增 %d（本工单脚本从不打开它们，只做 stat；没有运行 test_terran_v3.py） |' % (len(now_stat), len(sealed_changed), len(sealed_new)),
         '| `manifests/t_val.json` 的 SHA-256 相对基线 | %s |' % ('未变' if val_manifest_same else '**变了**'),
         '| `runs/t_val/` 下的结果标签 | %s |' % (val_tags or '（空）'),
         '| `terran/` 下自开工以来新增或修改的文件 | %d%s |' % (len(terran_new), '' if not terran_new else '：%s' % terran_new[:8]),
         '| 其余冻结区（manifests、zerg、zerg_rl、rl_v3 源码）自开工以来被修改的既有文件 | %d%s |' % (len(frozen), '' if not frozen else '：%s' % frozen[:8]),
         '| `rl_v4/` 源码自开工以来新增或修改的文件（工单预告 GPT 并行开发 G-11，非本工单所为） | %d%s |' % (len(rlv4_new), '' if not rlv4_new else '：%s' % rlv4_new[:8]),
         '| 根盘 / 可用 | %.2f GB（基线 %.2f GB，熔断线 1.5 GB） |' % (free('/') / 2**30, base['root_free_bytes'] / 2**30),
         '| 数据盘 /home/ubuntu/yunpan 可用 | %.1f GB（基线 %.1f GB，熔断线 30 GB） |' % (free(str(RS)) / 2**30, base['data_free_bytes'] / 2**30)]
    L.append('')
    text = '\n'.join(L) + '\n'
    (STATE / 'l11_final_check.md').write_text(text)
    print(text)
    gpu_mine = [pid for pid in gpu_pids if (Path('/proc/%d/environ' % pid)).is_file() and TAG in (Path('/proc/%d/environ' % pid)).read_bytes()]
    clean = (not sc2_mine and gpu != 'unknown' and not gpu_mine and (not watchdog or not (STATE / 'DRIVER_DONE').exists())
             and not [p for p in mine if 'l11_watchdog.py' not in p['command']] and not g10 and not protected and not extra
             and not sealed_changed and not sealed_new and val_manifest_same and not terran_new and not frozen)
    return 0 if clean else 1


if __name__ == '__main__':
    if len(sys.argv) > 1 and sys.argv[1] == 'ledger':
        ledger()
        sys.exit(0)
    sys.exit(final_check())
