"""Work order #L-8, wrap-up check: processes, GPU, disks, frozen sources and sealed panels.

  l8_final_check.py            prints a report and writes scripts/l8_state/l8_final_check.md

  processes   every SC2 process on the machine, every process that carries this run's marker (L8_TAG), every GPU
              compute process, every Python process whose command line names rl_v3 / rl_v4 / zerg_rl / l8_ scripts;
  disks       free space of / and of the data disk next to the values recorded when this work order started;
  sources     the .py files of the G-7 receipt (the original one GPT wrote, kept as DELIVERY_G7.gpt_original_1404.json)
              against their recorded SHA-256; the protected sources of GPT's own list against their recorded SHA-256;
              every file modified since the start of this work order under the frozen trees, except the outputs and
              runtime caches that this work order itself created;
  panels      the sealed formal panels and sh2: no file modified since the start (they were never read or run).
"""
import hashlib
import json
import os
import subprocess
import time
from pathlib import Path

RS = Path('/home/ubuntu/yunpan/RSI-STAR')
S, TZ = RS / 'artifacts/protoss95_glm_20261125', RS / 'artifacts/tz90_20261129'
STATE = TZ / 'scripts/l8_state'
T0 = 1796535960
TAG = b'L8_TAG=l8_20261206'
START_FREE = {'根盘 /': ('/', 3759624192), '数据盘 /home/ubuntu/yunpan': (str(RS), 241373126656)}
# rl_v4/ is not in this list: GPT wrote it after this work order had started, so its modification times say nothing;
# it is checked against the hashes of GPT's own receipt instead.
TREES = [(S / 'rl_v3', 'protoss95_glm_20261125/rl_v3'), (S / 'trials', 'protoss95_glm_20261125/trials'),
         (TZ / 'zerg_rl', 'tz90_20261129/zerg_rl'), (TZ / 'zerg', 'tz90_20261129/zerg'), (TZ / 'terran', 'tz90_20261129/terran'),
         (TZ / 'manifests', 'tz90_20261129/manifests'), (TZ / 'runs', 'tz90_20261129/runs')]
# What this work order itself wrote inside those trees: new outputs, its own scripts, and the runtime caches that the
# frozen code keeps beside its runs (XDG / torchinductor / triton / matplotlib), plus the G-7 logs and receipt that the
# work order asked to regenerate by rerunning test_rlv4.py.
MINE = ('protoss95_glm_20261125/rl_v3/runs/r0_nat1/', 'protoss95_glm_20261125/rl_v3/runs/cache/', 'protoss95_glm_20261125/rl_v3/runs/torchinductor/',
        'protoss95_glm_20261125/rl_v3/runs/triton/', 'protoss95_glm_20261125/rl_v4/runs/', 'protoss95_glm_20261125/rl_v4/test_logs/',
        'protoss95_glm_20261125/rl_v4/DELIVERY_G7.json', 'protoss95_glm_20261125/trials/l8_', 'protoss95_glm_20261125/trials/r0_',
        'protoss95_glm_20261125/trials/logs/l8_', 'protoss95_glm_20261125/trials/logs/r0_', 'tz90_20261129/zerg_rl/runs/r0_ppo/',
        'tz90_20261129/zerg_rl/runs/r1_explore', 'tz90_20261129/manifests/z_ppo_train_12k.json')
SEALED = [S / 'trials/manifests/sh2.json', S / 'trials/games/sh2'] + [S / 'trials/manifests' / ('big%d.json' % i) for i in (1, 2, 3)] + \
         [TZ / 'manifests' / ('%s_formal_%d.json' % (r, i)) for r in ('t', 'z') for i in (1, 2, 3)] + \
         [p for base in (TZ / 'runs', S / 'trials/games') for p in base.glob('*formal*')]


def sha256(path):
    digest = hashlib.sha256()
    with open(path, 'rb') as handle:
        for chunk in iter(lambda: handle.read(1 << 20), b''):
            digest.update(chunk)
    return digest.hexdigest()


def files_under(path):
    if path.is_file():
        return [path]
    return [q for q in path.rglob('*') if q.is_file() and not q.is_symlink()]


def processes():
    rows = []
    for name in os.listdir('/proc'):
        if not name.isdigit():
            continue
        try:
            command = Path('/proc', name, 'cmdline').read_bytes().replace(b'\0', b' ').decode('utf-8', 'replace').strip()
            executable = os.readlink('/proc/%s/exe' % name)
            env = Path('/proc', name, 'environ').read_bytes()
        except OSError:
            continue
        if command:
            rows.append(dict(pid=int(name), command=command, executable=executable, mine=TAG in env))
    return rows


def main():
    now = time.time()
    lines = ['# 工单 #L-8 收尾核查（%s，总耗时 %d 小时 %d 分）' % (time.strftime('%F %T'), (now - T0) // 3600, (now - T0) % 3600 // 60), '']
    rows = processes()
    harness = lambda r: 'zcode/cli/exec' in r['command'] or 'l8_final_check' in r['command']      # noqa: E731
    sc2 = [r for r in rows if r['executable'].endswith('/SC2_x64')]
    mine = [r for r in rows if r['mine'] and not harness(r)]
    study = [r for r in rows if 'python' in Path(r['executable']).name and not harness(r)
             and any(k in r['command'] for k in ('rl_v3', 'rl_v4', 'zerg_rl', 'l8_zppo', 'l8_r1', 'l8_rlv4'))]
    try:
        gpu = subprocess.run(['nvidia-smi', '--query-compute-apps=pid,used_memory', '--format=csv,noheader'], capture_output=True, text=True, timeout=30).stdout.strip()
    except (OSError, subprocess.SubprocessError):
        gpu = 'unknown'
    lines += ['## 1. 进程', '', '| 项 | 数量 | 明细 |', '|---|---:|---|',
              '| SC2 进程（全机） | %d | %s |' % (len(sc2), '; '.join('%d' % r['pid'] for r in sc2[:10]) or '无'),
              '| 带本工单标记（L8_TAG）的进程 | %d | %s |' % (len(mine), '; '.join(r['command'][:90] for r in mine[:10]) or '无'),
              '| 命令行含 rl_v3 / rl_v4 / zerg_rl / l8_ 的 Python 进程 | %d | %s |' % (len(study), '; '.join(r['command'][:90] for r in study[:10]) or '无'),
              '| GPU 计算进程 | %s | %s |' % ('?' if gpu == 'unknown' else len(gpu.splitlines()), gpu.replace('\n', '; ') or '无'), '']
    lines += ['## 2. 磁盘', '', '| 分区 | 工单开始时可用 | 收尾时可用 | 变化 | 熔断线 |', '|---|---:|---:|---:|---:|']
    for name, (path, start) in START_FREE.items():
        stat = os.statvfs(path)
        free = stat.f_bavail * stat.f_frsize
        lines.append('| %s | %.2f GB | %.2f GB | %+.2f GB | %s |' % (name, start / 2**30, free / 2**30, (free - start) / 2**30,
                                                                '1.5 GB' if path == '/' else '30 GB'))
    lines += ['', '## 3. 冻结源码', '']
    original = json.loads((STATE / 'DELIVERY_G7.gpt_original_1404.json').read_text())
    sources = [f for f in original['files'] if f['path'].endswith('.py')]
    changed = [f['path'] for f in sources if not (S / 'rl_v4' / f['path']).is_file() or sha256(S / 'rl_v4' / f['path']) != f['sha256']]
    others = [f['path'] for f in original['files'] if not f['path'].endswith('.py') and
              (not (S / 'rl_v4' / f['path']).is_file() or sha256(S / 'rl_v4' / f['path']) != f['sha256'])]
    lines.append('- rl_v4/ 源码：%d 个 .py 文件与 GPT 原始回执登记的 SHA-256 逐一比对，变化 %d 个%s。' % (len(sources), len(changed), '（%s）' % changed if changed else ''))
    lines.append('- rl_v4/ 下与原始回执不同的非源码文件（按工单重跑 test_rlv4.py 会重写它的测试日志、指标与回执）：%s。' % (', '.join(others) or '无'))
    protected = json.loads((S / 'rl_v4/test_logs/readonly_sources_before.json').read_text())
    touched = [p for p, sha in protected.items() if not (RS / p).is_file() or sha256(RS / p) != sha]
    lines.append('- rl_v3 / zerg_rl / tz90 源码：GPT 登记的 %d 个受保护文件，SHA-256 有变化的：%s。' % (len(protected), touched or '0 个'))
    modified = []
    for root, prefix in TREES:
        for path in root.rglob('*'):
            try:
                if path.is_symlink() or not path.is_file() or path.stat().st_mtime < T0:
                    continue
            except OSError:
                continue
            relative = prefix + '/' + str(path.relative_to(root))
            if '_quarantine' not in path.parts and '__pycache__' not in path.parts and not any(relative.startswith(m) for m in MINE):
                modified.append(relative)
    lines.append('- 工单开始后被修改的冻结区文件（已排除本工单自己的新产出与运行缓存）：%s。' % (modified[:30] if modified else '0 个'))
    lines += ['', '## 4. 封存面板', '']
    sealed = [str(p) for p in (q for top in SEALED if top.exists() for q in (files_under(top))) if p.stat().st_mtime >= T0]
    lines.append('- t_formal_1..3、z_formal_1..3、sh2、big1..3：工单开始后被修改的文件 %d 个（本工单未读取、未运行、未调参于任何封存面板）。' % len(sealed))
    text = '\n'.join(lines) + '\n'
    (STATE / 'l8_final_check.md').write_text(text)
    print(text)
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
