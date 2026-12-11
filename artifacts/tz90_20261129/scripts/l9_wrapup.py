"""Work order #L-9: the game ledger and the wrap-up safety check, in one file.

  l9_wrapup.py ledger         game ledger from the files this work order wrote -> l9_state/l9_ledger.md
  l9_wrapup.py                processes, GPU, disks, frozen sources, sealed panels -> l9_state/l9_final_check.md

Ledger numbers are counts of result.json files under this work order's output roots (quarantined leftovers excluded).
The check compares the 66 protected sources with the hashes recorded by G-8 (rl_v4/g8_logs/readonly_sources_before.json),
every file of the G-8 receipt (rl_v4/DELIVERY_G8.json) and the receipt itself with the copy taken before the re-test,
and lists anything modified since the start of the work order under the sealed panels and the frozen trees (the
frozen code's own admission guard reads the sealed manifests' seed lists while excluding them; that is unchanged).

rl_v4 is shared with the G-series agent, which delivers into the same directory while this work order runs. Files that
differ from the G-8 receipt are therefore compared once more with the newest later receipt (DELIVERY_G*.json): a
difference that the later receipt lists as its own modification is attributed to it, anything else is unexplained.
Processes are this work order's only when they carry its marker; other agents' SC2 / GPU processes are counted, never
signalled, and never counted as ours.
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
STATE = TZ / 'scripts/l9_state'
T0 = int(os.environ.get('L9_T0', 1796644793))
TAG = b'L9_TAG=l9_20261207'


def sha256(path):
    digest = hashlib.sha256()
    with open(path, 'rb') as handle:
        for chunk in iter(lambda: handle.read(1 << 20), b''):
            digest.update(chunk)
    return digest.hexdigest()


def count(roots, exclude_quarantine=True):
    total = 0
    for root in roots:
        for path in Path(root).rglob('result.json'):
            if exclude_quarantine and '_quarantine' in path.parts:
                continue
            total += 1
    return total


def ledger():
    rows = []
    a = TZ / 'runs/l9_audit/z_expert_traces'
    rows.append(('A 追踪采集', 'BEST_Z_EXPERT 逐拍公开轨迹 z_dev 300 + z_dev2 300', count([a]), 'tz90_20261129/runs/l9_audit/z_expert_traces/'))
    bp = S / 'rl_v4/runs/l9_bc_protoss'
    rows.append(('B1 评估', '神族加权 BC colossus2x_lw025 在 nat1 前 1,000 局', count([bp]), 'protoss95_glm_20261125/rl_v4/runs/l9_bc_protoss/'))
    bz = S / 'rl_v4/runs/l9_bc_zerg'
    # counted one by one: base_bc_s3_h128/eval_z_dev is a link to the L-7 games (reused, not played here)
    b2 = [bz / 'base_bc_s3_h128/eval_z_dev2'] + [bz / arm / ('eval_%s' % s) for arm in ('wins_only', 'lw025') for s in ('z_dev', 'z_dev2')]
    rows.append(('B2 评估', 'bc_s3_h128 补 z_dev2 300 + 胜局过滤 BC 两臂各 z_dev 300 + z_dev2 300', count([p for p in b2 if p.is_dir()]), 'protoss95_glm_20261125/rl_v4/runs/l9_bc_zerg/'))
    demo = TZ / 'zerg_rl/runs/demo_4k_part2'
    rows.append(('B2 示范扩充（可选）', 'BEST_Z_EXPERT 在 z_train_8k 位置 4000..7999 的专家示范', count([demo]) if demo.is_dir() else 0, 'tz90_20261129/zerg_rl/runs/demo_4k_part2/'))
    c = S / 'rl_v4/runs/l9_round1'
    training = count([p for p in c.glob('*/g*/sample')]) if c.is_dir() else 0
    evaluation = count([p for p in c.glob('*/eval_*') if p.is_dir()]) if c.is_dir() else 0
    rows.append(('C 训练采样', 'G-8 Round 1 各组 × 10 代 × 400 条轨迹', training, 'protoss95_glm_20261125/rl_v4/runs/l9_round1/<组>/gNN/sample/'))
    rows.append(('C 评估', '各组终局模型在 z_dev 300 + z_dev2 300（潜变量组每个 z）', evaluation, '…/l9_round1/<组>/eval_<split>/[z<k>/]'))
    d = [TZ / 'runs' / s / 'l9_audit_t_v2_conf_nofm' for s in ('t_dev', 't_dev2')]
    rows.append(('D 轨迹复现', 't_v2_conf_nofm 精简逐拍轨迹 t_dev 300 + t_dev2 300', count(d), 'tz90_20261129/runs/<split>/l9_audit_t_v2_conf_nofm/'))
    smoke = S / 'rl_v4/runs/l9_smoke'
    rows.append(('C 命令冒烟', '阶段 C 各命令上真机冒烟（K=4 轮转采集 4 局 + K=0 采集 2 局，各 1 次极小更新）', count([smoke]) if smoke.is_dir() else 0,
                 'protoss95_glm_20261125/rl_v4/runs/l9_smoke/'))
    total = sum(r[2] for r in rows)
    L = ['# 工单 #L-9 SC2 对局预算账本（%s）' % time.strftime('%F %T'), '', '| 阶段 | 内容 | 对局数 | 路径（相对 artifacts/） |', '|---|---|---:|---|']
    L += ['| %s | %s | %d | %s |' % r for r in rows]
    L += ['', '合计：%d 局。只读复用、未新开：历史 t_v2_conf_nofm / z_v1_clean_fm48 的记录、L-8 Round 1 的 r1_explore 评估、G 示范与 demo_4k、bc_s3_h128 在 z_dev 上的 300 局（L-7）。' % total]
    text = '\n'.join(L) + '\n'
    (STATE / 'l9_ledger.md').write_text(text)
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
    # the harness shell, this check itself and the driver that runs it are not leftovers of the work order
    harness = lambda p: any(k in p['command'] for k in ('zcode/cli/exec', 'l9_wrapup.py', 'l9_driver.py'))   # noqa: E731
    sc2 = [p for p in procs if p['executable'].endswith('/SC2_x64')]
    sc2_mine = [p['pid'] for p in sc2 if p['mine']]
    mine = [p for p in procs if p['mine'] and not harness(p)]
    watchdog = [p for p in mine if 'l9_watchdog.py' in p['command']]
    study = [p for p in procs if 'python' in Path(p['executable']).name and not harness(p) and 'l9_watchdog.py' not in p['command']
             and any(k in p['command'] for k in ('rl_v3', 'rl_v4', 'zerg_rl', 'l9_', 'run_eval', 'l7_slices'))]   # the watchdog has its own row
    study_mine = [p for p in study if p['mine']]
    try:
        gpu = subprocess.run(['nvidia-smi', '--query-compute-apps=pid,used_memory', '--format=csv,noheader'], capture_output=True, text=True, timeout=30).stdout.strip()
    except (OSError, subprocess.SubprocessError):
        gpu = 'unknown'
    gpu_pids = [int(line.split(',')[0]) for line in gpu.splitlines() if line.split(',')[0].strip().isdigit()] if gpu != 'unknown' else []
    gpu_mine = [pid for pid in gpu_pids if tagged(pid)]
    def df(path):
        stat = os.statvfs(path)
        return stat.f_bavail * stat.f_frsize
    root0, data0 = 2948 * 2**20, 212999 * 2**20
    root1, data1 = df('/'), df(str(RS))
    protected = json.loads((S / 'rl_v4/g8_logs/readonly_sources_before.json').read_text())
    changed = [name for name, digest in protected.items() if not (RS / name).is_file() or sha256(RS / name) != digest]
    # rl_v4 against the G-8 receipt, and against the newest later receipt of the G-series agent (if any)
    def receipt(path):
        return json.loads(path.read_text())
    def differs(rec):
        return [f['path'] for f in rec['files'] if not (S / 'rl_v4' / f['path']).is_file() or sha256(S / 'rl_v4' / f['path']) != f['sha256']]
    g8 = receipt(S / 'rl_v4/DELIVERY_G8.json')
    receipt_changed = differs(g8)
    later = sorted((p for p in (S / 'rl_v4').glob('DELIVERY_G*.json') if p.name != 'DELIVERY_G8.json'),
                   key=lambda p: str(receipt(p).get('generated_utc', '')))
    later_name, later_changed, unexplained = '无', [], []
    if later:
        rec = receipt(later[-1])
        later_name = later[-1].name
        later_changed = differs(rec)
        own = {f['path'] for f in rec['files'] if f.get('status') in ('modified', 'added')}
        unexplained = [f for f in receipt_changed if f not in own]
    else:
        unexplained = list(receipt_changed)
    before = (STATE / 'g8_retest/before.sha256').read_text() if (STATE / 'g8_retest/before.sha256').is_file() else ''
    receipt_same = all(sha256(S / 'rl_v4' / line.split('  ', 1)[1]) == line.split('  ', 1)[0] for line in before.splitlines() if line.strip()) if before else None
    sealed = [TZ / 'manifests' / ('%s_formal_%d.json' % (r, i)) for r in ('t', 'z') for i in (1, 2, 3)] + \
             [S / 'trials/manifests/sh2.json'] + [S / 'trials/manifests' / ('big%d.json' % i) for i in (1, 2, 3)]
    sealed += [p for base in (TZ / 'runs', S / 'trials/games') for p in base.glob('*formal*')] + list((S / 'trials/games/sh2').glob('*'))
    touched = []
    for top in sealed:
        if not top.exists():
            continue
        for p in ([top] if top.is_file() else top.rglob('*')):
            if p.is_file() and p.stat().st_mtime >= T0:
                touched.append(str(p))
    frozen = []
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
                    'protoss95_glm_20261125/rl_v3/runs/', 'tz90_20261129/zerg_rl/runs/', 'protoss95_glm_20261125/trials/logs/l9_')):
                frozen.append(relative)
    if not receipt_changed:
        rl4 = '是'
    elif later and not unexplained and not later_changed:
        rl4 = '否：变了 %d 个（%s），全部是 %s 登记为自身修改的文件；本工单对 rl_v4 源码零改动' % (len(receipt_changed), '、'.join(receipt_changed), later_name)
    else:
        rl4 = '否：变了 %d 个（%s）%s' % (len(receipt_changed), '、'.join(receipt_changed),
                                      ('；其中未见于 %s 的：%s' % (later_name, unexplained)) if unexplained else '')
    L = ['# 工单 #L-9 终局安全核查回执（%s，总耗时 %d 小时 %d 分）' % (time.strftime('%F %T'), (now - T0) // 3600, (now - T0) % 3600 // 60), '',
         '| 项 | 结果 |', '|---|---|',
         '| SC2 进程 | 全机 %d，其中本工单 %d |' % (len(sc2), len(sc2_mine)),
         '| GPU 计算/训练进程 | %s |' % ('未知（nvidia-smi 不可用）' if gpu == 'unknown' else '全机 %d，其中本工单 %d' % (len(gpu_pids), len(gpu_mine))),
         '| 看门狗进程 | %d%s |' % (len(watchdog), '' if not watchdog else '（驱动器仍在收尾时属正常：驱动器退出后收尾链写入 FINISHED，看门狗随即自行退出）'),
         '| 本工单其余进程 | %d |' % len([p for p in mine if 'l9_watchdog.py' not in p['command']]),
         '| 命令行含 rl_v3 / rl_v4 / zerg_rl / l9_ / run_eval 的 Python 进程 | 全机 %d，其中本工单 %d |' % (len(study), len(study_mine)),
         '| 66 个受保护源码 SHA-256（G-8 登记值）全部未变 | %s%s |' % ('是' if not changed else '否', '' if not changed else '：变了 %s' % changed),
         '| rl_v4 交付文件相对 G-8 回执未变 | %s |' % rl4,
         '| rl_v4 现状与最新回执 %s 登记的每个文件一致 | %s |' % (later_name, '—（没有更新的回执）' if not later else ('是' if not later_changed else '否：%s' % later_changed)),
         '| DELIVERY_G8.json 与复验前一致（复验后已原样恢复） | %s |' % ('是' if receipt_same else '否' if receipt_same is False else '未复验'),
         '| 封存正式面板 t_formal_1..3 / z_formal_1..3 / sh2 / big1..3 自开工以来被修改的文件 | %d |' % len(touched),
         '| 冻结区（rl_v3、trials、zerg_rl、zerg、terran、manifests）自开工以来被修改的既有文件（排除本工单输出与缓存） | %d%s |' % (len(frozen), '' if not frozen else '：%s' % frozen[:10]),
         '| 根盘 / 可用 | %.2f GB（开工 %.2f GB，熔断线 1.5 GB） |' % (root1 / 2**30, root0 / 2**30),
         '| 数据盘 /home/ubuntu/yunpan 可用 | %.1f GB（开工 %.1f GB，熔断线 30 GB） |' % (data1 / 2**30, data0 / 2**30)]
    L.append('')
    text = '\n'.join(L) + '\n'
    (STATE / 'l9_final_check.md').write_text(text)
    print(text)
    # The watchdog is meant to outlive the driver; it is only a leftover once the driver is gone.
    clean = (not sc2_mine and gpu != 'unknown' and not gpu_mine and (not watchdog or not (STATE / 'DRIVER_DONE').exists())
             and not study_mine and not changed and not unexplained and not later_changed and not touched and not frozen)
    return 0 if clean else 1


if __name__ == '__main__':
    if len(sys.argv) > 1 and sys.argv[1] == 'ledger':
        ledger()
        sys.exit(0)
    sys.exit(final_check())
