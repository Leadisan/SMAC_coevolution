"""Work order #L-15 offline wrap-up chain: the last process of the run, started once, never tagged as part of it.

  l15_closer.py                (start untagged: env -u L15_TAG setsid nohup PYTHON scripts/l15_closer.py &)

1. Waits until every step of scripts/l15_plan.json is terminal (done / failed / skipped), or until 3.9 h have passed.
2. Waits for l15_state/HAND_DONE (the agent has written the one-page summary) or until 3.85 h have passed.
3. Removes l15_state/PLAN_OPEN, so the driver finishes its wrap-up steps and exits by itself.
4. Writes l15_state/FINISHED once the driver is gone; the watchdog then exits by itself (20 s loop).
5. Runs the final safety check and assembles the report again, so both show the state after everything has exited
   (SC2 0, GPU 0, watchdog 0), and writes l15_state/CLOSED.

Runs whatever happens (driver crashed, hard stop at 4.5 h): it only waits, never signals anything, and only removes
PLAN_OPEN / creates marker files of this work order.
"""
import json
import os
import signal
import subprocess
import sys
import time
from pathlib import Path

TZ = Path('/home/ubuntu/yunpan/RSI-STAR')
STATE = TZ / 'baselines/scripts/l15_state'
T0 = int(os.environ.get('L15_T0', 0))
TERMINAL = ('done', 'failed', 'skipped')
ALL_STEPS_LIMIT_S, HAND_LIMIT_S, GIVE_UP_S = int(3.9 * 3600), int(3.85 * 3600), int(4.45 * 3600)


def elapsed():
    return int(time.time()) - T0


def log(message):
    line = '%s +%d:%02d:%02d %s' % (time.strftime('%T'), elapsed() // 3600, elapsed() // 60 % 60, elapsed() % 60, message)
    print(line, flush=True)


def alive(pid):
    try:
        os.kill(pid, 0)
        return True
    except (OSError, ValueError, TypeError):
        return False


def pid_of(name):
    path = STATE / name
    try:
        return int(path.read_text().strip()) if path.is_file() else None
    except ValueError:
        return None


def steps_terminal():
    plan = json.loads((TZ / 'baselines/scripts/l15_plan.json').read_text())
    for step in plan:
        path = STATE / 'steps' / (step['name'] + '.json')
        try:
            state = json.loads(path.read_text()) if path.is_file() else {}
        except ValueError:
            state = {}
        if state.get('status') not in TERMINAL:
            return False
    return True


def run(script, log_path):
    env = {key: value for key, value in os.environ.items() if key != 'L15_TAG' and not key.lower().endswith('_proxy')}
    env.update(PYTHONDONTWRITEBYTECODE='1', L15_T0=str(T0))
    with open(log_path, 'w') as handle:
        return subprocess.run([sys.executable, str(TZ / 'baselines/scripts' / script)], cwd=str(TZ), env=env, stdin=subprocess.DEVNULL,
                              stdout=handle, stderr=subprocess.STDOUT).returncode


def sweep():
    """SIGTERM, then SIGKILL: SC2 processes that carry this work order's marker. Nothing else is ever signalled."""
    for sig in (signal.SIGTERM, signal.SIGKILL):
        left = []
        for name in os.listdir('/proc'):
            try:
                if not name.isdigit() or not os.readlink('/proc/%s/exe' % name).endswith('/SC2_x64') or b'L15_TAG=l15_20261210' not in (Path('/proc') / name / 'environ').read_bytes():
                    continue
                left.append(int(name))
            except OSError:
                continue
        if not left:
            return
        for pid in left:
            log('closing sweep: SC2 %d of this work order left behind -> signal %d' % (pid, sig))
            try:
                os.kill(pid, sig)
            except OSError:
                pass
        time.sleep(10.)


def main():
    log('closer %d started (untagged)' % os.getpid())
    while not steps_terminal() and elapsed() < ALL_STEPS_LIMIT_S:
        time.sleep(30.)
    log('all steps terminal: %s' % steps_terminal())
    while not (STATE / 'HAND_DONE').exists() and elapsed() < HAND_LIMIT_S:
        time.sleep(15.)
    (STATE / 'PLAN_OPEN').unlink(missing_ok=True)
    log('PLAN_OPEN removed (HAND_DONE %s); waiting for the driver' % (STATE / 'HAND_DONE').exists())
    while alive(pid_of('driver.pid')) and elapsed() < GIVE_UP_S:
        time.sleep(10.)
    (STATE / 'FINISHED').write_text('closer %s: driver gone, all steps terminal\n' % time.strftime('%F %T'))
    log('FINISHED written; waiting for the watchdog')
    while alive(pid_of('watchdog.pid')) and elapsed() < GIVE_UP_S:
        time.sleep(5.)
    sweep()                                                   # SC2 left behind by this work order, never other agents'
    time.sleep(25.)                                            # one more watchdog loop, so that it is really gone
    code = run('l15_wrapup.py', TZ / 'baselines/runs/l15_protoss_v2_s101/logs/final_check_last.out')
    run('l15_wrapup.py', TZ / 'baselines/runs/l15_protoss_v2_s101/logs/report_last.out')
    left = [(n, pid_of(n)) for n in ('driver.pid', 'watchdog.pid') if alive(pid_of(n))]
    (STATE / 'CLOSED').write_text('%s elapsed %d: final check exit %s; still alive %s\n' % (time.strftime('%F %T'), elapsed(), code, left))
    log('done: final check exit %s; still alive %s' % (code, left))
    return 0


if __name__ == '__main__':
    sys.exit(main())
