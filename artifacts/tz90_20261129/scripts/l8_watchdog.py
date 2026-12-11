"""Work order #L-8 watchdog: every iron rule of the work order, checked every 20 seconds. Standard library only.

  l8_watchdog.py            (start once, in its own session: setsid nohup ... &)

Processes of this run are recognised ONLY by the marker L8_TAG in /proc/<pid>/environ (inherited by every child,
SC2 included). SC2 or Python processes without the marker belong to somebody else's job and are never signalled.
The agent's own foreground tool shells (command line contains the harness marker) are never signalled either.

  Rule 1  zero writes to the root disk   / must keep ROOT_MIN_MB free, else everything stops.
                                        Every L-8 SC2 process must carry a TMPDIR inside /home/ubuntu/yunpan/RSI-STAR.
  Rule 3  SC2 and resource hygiene       no L-8 SC2 process may carry a proxy variable; never more than MAX_SC2
                                        L-8 SC2 processes for longer than STACK_GRACE_S (no stacked groups).
  Rule 4  hard circuit breakers          data disk below DATA_MIN_GB -> everything stops at once.
                                        NaN / non-finite training metric or illegal action in a sampling log ->
                                        that arm is stopped at once and recorded (ARM_STOP_<arm>); others go on.
  Rule 5  time guard                     SOFT_S (6.5 h): STOP flag, no new arm; the running arm finishes and is
                                        evaluated by the drivers. HARD_S: everything of this run is terminated.
Every loop writes one status line; violations go to INCIDENTS.jsonl and to the STOP / ARM_STOP_<arm> marker files.
"""
import json
import os
import re
import signal
import sys
import time
from pathlib import Path

RS = Path('/home/ubuntu/yunpan/RSI-STAR')
STATE = RS / 'artifacts/tz90_20261129/scripts/l8_state'
LOGROOT = RS / 'artifacts/tz90_20261129/logs'
T0 = int(os.environ.get('L8_T0', 1796535960))                                   # 2026-12-06 13:46:00
TAG = b'L8_TAG=l8_20261206'
DATA_MIN_GB, ROOT_MIN_MB = 30, 1500
SOFT_S, HARD_S = int(6.5 * 3600), int(7.5 * 3600)
MAX_SC2, STACK_GRACE_S = 24, 90
LOOP_S = 20
PROXIES = (b'http_proxy=', b'https_proxy=', b'HTTP_PROXY=', b'HTTPS_PROXY=', b'all_proxy=', b'ALL_PROXY=')
TMPDIR_OK = re.compile(rb'TMPDIR=/home/ubuntu/yunpan/RSI-STAR/[^/]')
NAN = re.compile(rb'NaN|non-finite|Infinity')
ILLEGAL = re.compile(rb'Illegal final action|illegal |outside its contract|empty contract|malformed |'
                     rb'invalid controlled|G shadow mismatch')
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
    """Every readable process, with the flags 'mine' (marker present) and 'sc2'."""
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


def incident(kind, detail):
    with (STATE / 'INCIDENTS.jsonl').open('a') as handle:
        handle.write(json.dumps(dict(time=time.strftime('%F %T'), elapsed_s=elapsed(), kind=kind, detail=detail)) + '\n')


def stop(reason):
    if not (STATE / 'STOP').exists():
        (STATE / 'STOP.reason').write_text(reason + '\n')
        (STATE / 'STOP').write_text('elapsed %s: %s\n' % (hhmmss(elapsed()), reason))
        incident('STOP', reason)


def signallable(info):
    """Only this run's own processes, never the agent's foreground tool shells."""
    return info['mine'] and HARNESS not in info['command']


def terminate(infos, grace):
    """SIGTERM, wait, SIGKILL; returns (signalled pids, killed pids)."""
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


def scan_logs(offsets):
    """New bytes of this run's training and sampling logs: NaN / non-finite metrics, illegal actions."""
    """Training logs: logs/l8_<phase>/<arm>/gNN_train.log. Sampling logs: the rollout processes write
    <runs>/<arm>/gNN/sample/wNN.log, identified by their 'sample' directory."""
    found = []
    sources = sorted(LOGROOT.glob('l8_*/**/*.log'))
    sources += sorted((RS / 'artifacts/tz90_20261129/zerg_rl/runs').glob('*/*/g*/sample/*.log'))       # zerg_rl collector: <run>/<arm>/gNN/sample/
    sources += sorted((RS / 'artifacts/protoss95_glm_20261125/rl_v4/runs').glob('*/*/g*/sample/*.log'))  # rl_v4 collector: <run>/<group>/gNN/sample/
    for path in sources:
        if 'train' in path.name:
            kind, arm = 'train', path.parent.name
        elif path.parent.name == 'sample':
            kind, arm = 'sample', path.parents[2].name
        else:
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
        pattern = NAN if kind == 'train' else ILLEGAL
        hit = pattern.search(chunk)
        if hit:
            context = chunk[max(0, hit.start() - 80):hit.end() + 120].decode('utf-8', 'replace').replace('\n', ' ')
            found.append((arm, kind, context, str(path)))
    return found


def main():
    STATE.mkdir(parents=True, exist_ok=True)
    (STATE / 'watchdog.pid').write_text(str(os.getpid()))
    offsets, stacked_since = {}, None
    print('watchdog %d started %s, elapsed %s; soft stop at %s, hard stop at %s' % (
        os.getpid(), time.strftime('%T'), hhmmss(elapsed()), hhmmss(SOFT_S), hhmmss(HARD_S)), flush=True)
    while True:
        now, reasons = elapsed(), []
        procs = processes()
        mine = [p for p in procs if p['mine']]
        mine_sc2 = [p for p in mine if p['sc2']]
        foreign = [p['pid'] for p in procs if p['sc2'] and not p['mine']]
        data_gb, root_mb = free_bytes('/home/ubuntu/yunpan') / 2**30, free_bytes('/') / 2**20

        # Rule 1 + Rule 4: disks.
        if root_mb < ROOT_MIN_MB:
            reasons.append('root disk below %d MB (%.0f MB)' % (ROOT_MIN_MB, root_mb))
        if data_gb < DATA_MIN_GB:
            reasons.append('data disk below %d GB (%.1f GB)' % (DATA_MIN_GB, data_gb))
        # Rule 1: SC2 temporary directories must stay on the data disk.
        outside = [p['pid'] for p in mine_sc2 if not TMPDIR_OK.search(p['env'])]
        if outside:
            reasons.append('SC2 without a TMPDIR inside RSI-STAR: %s' % outside[:5])
        # Rule 3: proxies, and never two stacked SC2 groups.
        proxied = [p['pid'] for p in mine_sc2 if any(key in p['env'] for key in PROXIES)]
        if proxied:
            reasons.append('SC2 started with a proxy variable: %s' % proxied[:5])
        if len(mine_sc2) > MAX_SC2:
            stacked_since = stacked_since or time.time()
            if time.time() - stacked_since > STACK_GRACE_S:
                reasons.append('%d SC2 processes of this run at once (stacked groups)' % len(mine_sc2))
        else:
            stacked_since = None
        # Rule 4: NaN / illegal actions stop the arm they occur in.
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
        # Rule 5: time.
        if now >= HARD_S:
            reasons.append('hard time limit %s reached' % hhmmss(HARD_S))
        elif now >= SOFT_S:
            stop('time guard: 6.5 h reached, no new arm starts')

        if reasons:
            stop('; '.join(reasons))
            signalled, killed = terminate(mine, 20)
            line = 'VIOLATION %s -> terminated %d process(es), killed %d' % ('; '.join(reasons), len(signalled), len(killed))
            print(line, flush=True)
            incident('TERMINATE', line)
        state = 'STOPPED: ' + (STATE / 'STOP.reason').read_text().strip() if (STATE / 'STOP').exists() else 'running'
        status = '%s elapsed %s | data %.1f GB root %.0f MB | L8 SC2 %d, L8 proc %d, foreign SC2 %d | %s\n' % (
            time.strftime('%T'), hhmmss(now), data_gb, root_mb, len(mine_sc2), len(mine), len(foreign), state)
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
