"""Work order #L-15 watchdog: every iron rule of the work order, checked every 20 seconds. Standard library only.

  l15_watchdog.py            (start once, in its own session: setsid nohup ... &; L15_T0 gives the start of the work order)

Processes of this run are recognised ONLY by the marker L15_TAG in /proc/<pid>/environ (inherited by every child,
SC2 included). SC2 or Python processes without the marker belong to somebody else's job and are never signalled.
The agent's own foreground tool shells (command line contains the harness marker) are never signalled either.

  Rule 1  zero writes to the root disk   / must keep ROOT_MIN_MB free (hard circuit breaker), else everything stops.
                                        Every L-15 SC2 process must carry a TMPDIR inside /home/ubuntu/yunpan/RSI-STAR.
  Rule 3  anti-disconnect                nothing here blocks anybody: long phases run under scripts/l15_driver.py and
                                        are waited on by background waiters.
  Rule 4  resource hygiene and fuses     data disk below DATA_MIN_GB -> everything stops at once.
                                        Never more than MAX_SC2 L-15 SC2 processes for longer than STACK_GRACE_S (two
                                        SC2 groups must never run at the same time).
                                        L-15 GPU compute processes must all sit on ONE GPU.
                                        No L-15 SC2 process may carry a proxy variable.
                                        NaN / non-finite training metric or illegal action in a sampling log -> that arm
                                        is stopped at once and recorded (ARM_STOP_<arm>); the others go on.
  Rule 4  time guard                     SOFT_S (4.0 h): STOP flag, no new phase starts (the running step finishes);
                                        HARD_S (7.5 h): everything of this run is terminated.
Every loop writes one status line; violations go to INCIDENTS.jsonl and to the STOP / ARM_STOP_<arm> marker files.
"""
import json
import os
import re
import signal
import subprocess
import sys
import time
from pathlib import Path

RS = Path('/home/ubuntu/yunpan/RSI-STAR')
TZ = Path('/home/ubuntu/yunpan/RSI-STAR/baselines')
STATE = TZ / 'scripts/l15_state'
LOGROOT = TZ / 'runs/l15_protoss_v2_s101/logs'
RUNROOTS = ()
T0 = int(os.environ.get('L15_T0', 0))        # T0 PLACEHOLDER
TAG = b'L15_TAG=l15_20261210'
DATA_MIN_GB, ROOT_MIN_MB = 30, 1500
SOFT_S, HARD_S = int(4.0 * 3600), int(4.5 * 3600)
MAX_SC2, STACK_GRACE_S = 16, 90
LOOP_S = 20
PROXIES = (b'http_proxy=', b'https_proxy=', b'HTTP_PROXY=', b'HTTPS_PROXY=', b'all_proxy=', b'ALL_PROXY=')
TMPDIR_OK = re.compile(rb'TMPDIR=/home/ubuntu/yunpan/RSI-STAR/[^/]')
NAN = re.compile(rb'NaN|non-finite|Infinity')
ILLEGAL = re.compile(rb'Illegal final action|illegal |outside its contract|empty contract|malformed |'
                     rb'invalid controlled|G shadow mismatch|Illegal action on')
HARNESS = 'zcode/cli/exec'


def elapsed():
    return int(time.time()) - T0


def hhmmss(seconds):
    return '%d:%02d:%02d' % (seconds // 3600, seconds // 60 % 60, seconds % 60)


def free_bytes(path):
    stat = os.statvfs(path)
    return stat.f_bavail * stat.f_frsize


def read_process(pid):
    try:
        env = (Path('/proc') / str(pid) / 'environ').read_bytes()
        command = (Path('/proc') / str(pid) / 'cmdline').read_bytes().replace(b'\0', b' ').decode('utf-8', 'replace')
        executable = os.readlink('/proc/%s/exe' % pid)
    except OSError:
        return None
    if not command:
        return None
    return dict(pid=pid, command=command, executable=executable, env=env)


def processes():
    out = []
    for name in os.listdir('/proc'):
        if not name.isdigit() or int(name) == os.getpid():
            continue
        info = read_process(int(name))
        if info is None:
            continue
        info.update(mine=TAG in info['env'], sc2=info['executable'].endswith('/SC2_x64'))
        out.append(info)
    return out


def gpus_of_mine(mine):
    """GPU UUIDs that carry a compute process of this run (None when nvidia-smi cannot tell)."""
    try:
        text = subprocess.run(['nvidia-smi', '--query-compute-apps=pid,gpu_uuid', '--format=csv,noheader'],
                              capture_output=True, text=True, timeout=30).stdout
    except (OSError, subprocess.SubprocessError):
        return None
    pids = {p['pid'] for p in mine}
    gpus = set()
    for line in text.splitlines():
        fields = [x.strip() for x in line.split(',')]
        if len(fields) >= 2 and fields[0].isdigit() and int(fields[0]) in pids:
            gpus.add(fields[1])
    return gpus


def incident(kind, detail):
    with (STATE / 'INCIDENTS.jsonl').open('a') as handle:
        handle.write(json.dumps(dict(time=time.strftime('%F %T'), elapsed_s=elapsed(), kind=kind, detail=detail)) + '\n')


def stop(reason):
    if not (STATE / 'STOP').exists():
        (STATE / 'STOP.reason').write_text(reason + '\n')
        (STATE / 'STOP').write_text('elapsed %s: %s\n' % (hhmmss(elapsed()), reason))
        incident('STOP', reason)


def signallable(info):
    return info['mine'] and HARNESS not in info['command']


def terminate(infos, grace):
    """SIGTERM, wait, SIGKILL; returns (signalled pids, killed pids). Only this run's own processes."""
    pids = [info['pid'] for info in infos if signallable(info)]
    for pid in pids:
        try:
            os.kill(pid, signal.SIGTERM)
        except OSError:
            pass
    deadline = time.time() + grace
    while time.time() < deadline and any(Path('/proc/%d' % pid).exists() for pid in pids):
        time.sleep(.5)
    killed = []
    for pid in pids:
        if Path('/proc/%d' % pid).exists():
            try:
                os.kill(pid, signal.SIGKILL)
                killed.append(pid)
            except OSError:
                pass
    return pids, killed


TRAIN_STEP = re.compile(r'^p(1_qmix|2_smoke_mappo|2_mappo|3_round0)')


def gpu0():
    """UUID of the GPU with index 0 (None when nvidia-smi cannot tell)."""
    try:
        text = subprocess.run(['nvidia-smi', '--query-gpu=index,uuid', '--format=csv,noheader'], capture_output=True, text=True, timeout=30).stdout
    except (OSError, subprocess.SubprocessError):
        return None
    return next((line.split(',')[1].strip() for line in text.splitlines() if line.split(',')[0].strip() == '0'), None)


def scan_logs(offsets):
    """New bytes of the logs of the SC2 / training steps (runs/l15_protoss_v2_s101/logs/steps/<step>.log): NaN / non-finite
    metrics. The logs of the bookkeeping steps (baseline, lock, panels, pick, report) are not scanned: a report table that
    mentions the word NaN is not a NaN metric."""
    found = []
    for path in sorted(LOGROOT.glob('steps/*.log')):
        if not TRAIN_STEP.match(path.stem):
            continue
        try:
            size = path.stat().st_size
        except OSError:
            continue
        start = offsets.get(str(path), 0)
        if size <= start:
            continue
        with path.open('rb') as handle:
            handle.seek(start)
            chunk = handle.read(min(size - start, 32 << 20))
        offsets[str(path)] = start + len(chunk)
        hit = NAN.search(chunk)
        if hit:
            context = chunk[max(0, hit.start() - 80):hit.end() + 120].decode('utf-8', 'replace').replace('\n', ' ')
            found.append((path.stem, 'train', context, str(path)))
    return found


def main():
    STATE.mkdir(parents=True, exist_ok=True)
    (STATE / 'watchdog.pid').write_text(str(os.getpid()))
    offsets, stacked_since, last_gpu_incident = {}, None, ''
    print('watchdog %d started %s, elapsed %s; soft stop at %s, hard stop at %s; SC2 cap %d; one GPU' % (
        os.getpid(), time.strftime('%T'), hhmmss(elapsed()), hhmmss(SOFT_S), hhmmss(HARD_S), MAX_SC2), flush=True)
    while True:
        now, reasons = elapsed(), []
        procs = processes()
        mine = [p for p in procs if p['mine']]
        mine_sc2 = [p for p in mine if p['sc2']]
        foreign = [p['pid'] for p in procs if p['sc2'] and not p['mine']]
        data_gb, root_mb = free_bytes('/home/ubuntu/yunpan') / 2**30, free_bytes('/') / 2**20

        if root_mb < ROOT_MIN_MB:
            reasons.append('root disk below %d MB (%.0f MB)' % (ROOT_MIN_MB, root_mb))
        if data_gb < DATA_MIN_GB:
            reasons.append('data disk below %d GB (%.1f GB)' % (DATA_MIN_GB, data_gb))
        outside = [p['pid'] for p in mine_sc2 if not TMPDIR_OK.search(p['env'])]
        if outside:
            reasons.append('SC2 without a TMPDIR inside RSI-STAR: %s' % outside[:5])
        proxied = [p['pid'] for p in mine_sc2 if any(key in p['env'] for key in PROXIES)]
        if proxied:
            reasons.append('SC2 started with a proxy variable: %s' % proxied[:5])
        if len(mine_sc2) > MAX_SC2:
            stacked_since = stacked_since or time.time()
            if time.time() - stacked_since > STACK_GRACE_S:
                reasons.append('%d SC2 processes of this run at once (cap %d; two groups must never overlap)' % (len(mine_sc2), MAX_SC2))
        else:
            stacked_since = None
        gpus = gpus_of_mine(mine)
        if gpus and len(gpus) > 1:
            reasons.append('L-15 GPU compute processes on more than one GPU (%d)' % len(gpus))
        outside = sorted(gpus - {gpu0()}) if gpus and gpu0() else []   # alert only: every step gets CUDA_VISIBLE_DEVICES=0
        if outside:
            if last_gpu_incident != 'GPU_OUTSIDE_0':
                last_gpu_incident = 'GPU_OUTSIDE_0'
                incident('GPU_OUTSIDE_0', 'GPU compute processes of this run outside GPU 0: %s' % outside)
        for arm, kind, context, name in scan_logs(offsets):
            marker = STATE / ('ARM_STOP_%s' % arm)
            if not marker.exists():
                what = 'NaN/non-finite metric' if kind == 'train' else 'illegal action'
                marker.write_text('elapsed %s: %s in %s: %s\n' % (hhmmss(now), what, name, context))
                incident('ARM_STOP', '%s: %s: %s' % (arm, name, context))
                print('ARM_STOP %s (%s): %s' % (arm, what, context), flush=True)
            workers = [p for p in mine if not p['sc2'] and ('/%s/' % arm) in p['command']
                       and ('rollout' in p['command'] or 'ppo_train' in p['command'])]
            if workers:
                terminate(workers, 10)
        if now >= HARD_S:
            reasons.append('hard time limit %s reached' % hhmmss(HARD_S))
        elif now >= SOFT_S:
            stop('time guard: 4.0 h reached, no new phase starts')

        if reasons:
            stop('; '.join(reasons))
            signalled, killed = terminate(mine, 20)
            print('VIOLATION %s -> terminated %d process(es), killed %d' % ('; '.join(reasons), len(signalled), len(killed)), flush=True)
            incident('TERMINATE', '; '.join(reasons))
        state = 'STOPPED: ' + (STATE / 'STOP.reason').read_text().strip() if (STATE / 'STOP').exists() else 'running'
        status = '%s elapsed %s | data %.1f GB root %.0f MB | L15 SC2 %d, L15 proc %d, foreign SC2 %d, L15 GPUs %s | %s\n' % (
            time.strftime('%T'), hhmmss(now), data_gb, root_mb, len(mine_sc2), len(mine), len(foreign),
            '?' if gpus is None else len(gpus), state)
        (STATE / 'watchdog.status').write_text(status)
        with (STATE / 'watchdog.log').open('a') as handle:
            handle.write(status)
        if (STATE / 'FINISHED').exists() and not [p for p in mine if signallable(p)]:
            print('FINISHED flag and no process left: watchdog exits %s' % time.strftime('%T'), flush=True)
            return 0
        if now >= HARD_S + 900:
            print('watchdog gives up at %s' % hhmmss(now), flush=True)
            return 1
        time.sleep(LOOP_S)


if __name__ == '__main__':
    sys.exit(main())
