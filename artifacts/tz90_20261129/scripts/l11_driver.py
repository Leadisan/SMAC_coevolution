"""Work order #L-11 master driver: runs the plan one step at a time, resumably, in the background.

  l11_driver.py                 run every step of scripts/l11_plan.json that has not finished yet
  l11_driver.py --dry-run       print the step order and exit
  l11_driver.py --only NAME     run one step (checks and markers as usual)

The plan is a JSON list of steps, re-read before every step, so later phases can be appended while it runs:

  {"name": "a_trace_zdev", "cmd": ["{SC2PY}", "scripts/l10_step.py", ...], "cwd": "{TZ}",
   "sc2": true, "gpu": false, "max_h": 2.5, "timeout_min": 60, "on_fail": "continue", "after_stop": false}

  cmd          argv; {SC2PY} {TRAINPY} {TZ} {S} {L11} {STATE} become interpreter / directory paths
  sc2          the step drives SC2 (never more than 20 processes): the driver waits until no SC2 process is left on
               the machine, so two SC2 groups can never overlap
  gpu          the step uses the one GPU: the driver waits until no GPU compute process is left
  max_h        optional: skip the step (recorded as skipped) once the work order has run this many hours
  timeout_min  optional: the step is terminated when it runs longer
  on_fail      "continue" (record the failure, go on) or "stop" (no further step starts)
  after_stop   true: the step also runs after the time guard set STOP (offline wrap-up only)

Before every step the driver honours the watchdog's STOP marker (no new phase after 6.5 h). Each step's status lives
in l11_state/steps/<name>.json, so a restarted driver never repeats a finished step. Only one driver can run at a time
(a lock file). Every step runs in its own process group and receives SIGTERM if the driver dies. While
l11_state/PLAN_OPEN exists the driver keeps waiting for more steps instead of exiting when the plan is complete.
"""
import argparse
import ctypes
import fcntl
import json
import os
import signal
import subprocess
import sys
import time
from pathlib import Path

TZ = Path('/home/ubuntu/yunpan/RSI-STAR/artifacts/tz90_20261129')
RS = TZ.parents[1]
L11 = TZ / 'scripts'
STATE = L11 / 'l11_state'
STEPS = STATE / 'steps'
PLAN = L11 / 'l11_plan.json'
LOGS = TZ / 'logs/l11_steps'
T0 = int(os.environ.get('L11_T0', 1796741070))
TERMINAL = ('done', 'failed', 'skipped')


def elapsed():
    return int(time.time()) - T0


def hhmmss(seconds):
    return '%d:%02d:%02d' % (seconds // 3600, seconds // 60 % 60, seconds % 60)


def log(message):
    line = '%s +%s %s' % (time.strftime('%T'), hhmmss(elapsed()), message)
    print(line, flush=True)
    with (TZ / 'logs/l11_driver.log').open('a') as handle:
        handle.write(line + '\n')


def expand(text):
    for key, value in (('{SC2PY}', os.environ['SC2PY']), ('{TRAINPY}', os.environ['TRAINPY']), ('{TZ}', str(TZ)),
                       ('{S}', os.environ['L11_S']), ('{L11}', str(L11)), ('{STATE}', str(STATE))):
        text = text.replace(key, value)
    return text


def marker(name):
    path = STEPS / (name + '.json')
    return json.loads(path.read_text()) if path.is_file() else None


def record(name, **fields):
    STEPS.mkdir(parents=True, exist_ok=True)
    path = STEPS / (name + '.json')
    state = json.loads(path.read_text()) if path.is_file() else dict(name=name)
    state.update(fields, time=time.strftime('%F %T'), elapsed_s=elapsed())
    path.write_text(json.dumps(state, indent=1, ensure_ascii=False) + '\n')
    return state


def pending(step):
    """No marker yet, or one left by a dead driver ("running"): this driver runs one step at a time."""
    state = marker(step['name'])
    return state is None or state.get('status') == 'running' or state.get('status') not in TERMINAL


def sc2_count():
    count = 0
    for name in os.listdir('/proc'):
        if name.isdigit():
            try:
                if os.readlink('/proc/%s/exe' % name).endswith('/SC2_x64'):
                    count += 1
            except OSError:
                pass
    return count


def gpu_users():
    try:
        text = subprocess.run(['nvidia-smi', '--query-compute-apps=pid', '--format=csv,noheader'], capture_output=True, text=True, timeout=30).stdout
    except (OSError, subprocess.SubprocessError):
        return -1
    return len([line for line in text.splitlines() if line.strip()])


def pdeathsig():
    try:
        ctypes.CDLL('libc.so.6').prctl(1, signal.SIGTERM, 0, 0, 0)      # PR_SET_PDEATHSIG
    except OSError:
        pass


def interrupted(signum, frame):
    raise KeyboardInterrupt('signal %d' % signum)


def run_step(step):
    name = step['name']
    cmd = [expand(str(x)) for x in step['cmd']]
    cwd = Path(expand(step.get('cwd', str(TZ))))
    LOGS.mkdir(parents=True, exist_ok=True)
    log_path = LOGS / (name + '.log')
    env = dict(os.environ, L11_TAG='l11_20261208', PYTHONDONTWRITEBYTECODE='1')
    for key in list(env):
        if key.lower().endswith('_proxy'):
            del env[key]
    started = time.time()
    record(name, status='running', started=time.strftime('%F %T'), cmd=cmd, log=str(log_path))
    log('step %s start: %s' % (name, ' '.join(cmd)[:300]))
    with log_path.open('ab') as handle:
        child = subprocess.Popen(cmd, cwd=str(cwd), env=env, stdin=subprocess.DEVNULL, stdout=handle,
                                 stderr=subprocess.STDOUT, start_new_session=True, preexec_fn=pdeathsig)
        limit = step.get('timeout_min')
        while True:
            code = child.poll()
            if code is not None:
                break
            if limit and time.time() - started > limit * 60:
                log('step %s exceeded %s minutes: terminated' % (name, limit))
                for sig in (signal.SIGTERM, signal.SIGKILL):
                    try:
                        os.killpg(child.pid, sig)
                    except OSError:
                        pass
                    try:
                        child.wait(timeout=60 if sig == signal.SIGTERM else 10)
                        break
                    except subprocess.TimeoutExpired:
                        continue
                code = child.returncode or -9
                break
            time.sleep(5.)
    seconds = round(time.time() - started, 1)
    ok = code == 0
    record(name, status='done' if ok else 'failed', exit=code, seconds=seconds)
    log('step %s %s: exit=%s, %.0f s' % (name, 'done' if ok else 'FAILED', code, seconds))
    return ok


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('--dry-run', action='store_true')
    parser.add_argument('--only')
    a = parser.parse_args()
    for sig in (signal.SIGINT, signal.SIGTERM, signal.SIGHUP):
        signal.signal(sig, interrupted)
    STEPS.mkdir(parents=True, exist_ok=True)
    plan = json.loads(PLAN.read_text())
    names = [step['name'] for step in plan]
    if len(set(names)) != len(names):
        raise SystemExit('duplicate step name in the plan')
    if a.dry_run:
        for step in plan:
            state = marker(step['name']) or {}
            print('%-8s %-22s sc2=%-5s gpu=%-5s %s' % (state.get('status', '-'), step['name'], step.get('sc2', False), step.get('gpu', False), ' '.join(step['cmd'])[:140]))
        return 0
    STATE.mkdir(parents=True, exist_ok=True)
    lock = (STATE / 'driver.lock').open('w')
    try:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
    except OSError:
        raise SystemExit('another driver is already running')
    (STATE / 'driver.pid').write_text(str(os.getpid()))
    log('driver %d started; plan %s (%d steps)' % (os.getpid(), PLAN, len(plan)))
    try:
        while True:
            plan = json.loads(PLAN.read_text())
            if a.only:
                plan = [step for step in plan if step['name'] == a.only]
                if not plan:
                    raise SystemExit('no such step: %s' % a.only)
            todo = [step for step in plan if pending(step)]
            if not todo:
                if a.only:
                    log('only-step finished')
                    return 0
                if (STATE / 'PLAN_OPEN').exists():
                    (STATE / 'driver.status').write_text('%s +%s waiting for more steps (PLAN_OPEN)\n' % (time.strftime('%T'), hhmmss(elapsed())))
                    time.sleep(20.)
                    continue
                log('plan complete')
                (STATE / 'DRIVER_DONE').write_text(time.strftime('%F %T') + '\n')
                return 0
            step = todo[0]
            name = step['name']
            if (STATE / 'STOP').exists() and not step.get('after_stop'):
                reason = (STATE / 'STOP.reason').read_text().strip() if (STATE / 'STOP.reason').exists() else 'STOP'
                record(name, status='skipped', reason='STOP: ' + reason)
                log('step %s SKIPPED: %s' % (name, reason))
                continue
            max_h = step.get('max_h')
            if max_h is not None and elapsed() >= max_h * 3600:
                record(name, status='skipped', reason='time: %.2f h >= %.2f h' % (elapsed() / 3600, max_h))
                log('step %s SKIPPED: elapsed %.2f h, limit %.2f h' % (name, elapsed() / 3600, max_h))
                continue
            waited = 0
            while (step.get('sc2') and sc2_count() > 0) or (step.get('gpu') and gpu_users() != 0):
                if waited == 0:
                    log('step %s waits for resources (SC2 %d, GPU users %d)' % (name, sc2_count(), gpu_users()))
                time.sleep(10.)
                waited += 10
                if waited > 1800:
                    record(name, status='failed', reason='resources busy for 30 minutes')
                    log('step %s FAILED: resources busy for 30 minutes' % name)
                    if step.get('on_fail') == 'stop':
                        return 1
                    break
            else:
                (STATE / 'driver.status').write_text('%s +%s running %s\n' % (time.strftime('%T'), hhmmss(elapsed()), name))
                if not run_step(step) and step.get('on_fail') == 'stop':
                    log('step %s failed with on_fail=stop: no further step' % name)
                    (STATE / 'DRIVER_STOPPED').write_text(time.strftime('%F %T') + ' after ' + name + '\n')
                    return 1
    except KeyboardInterrupt:
        log('driver interrupted')
        return 130
    finally:
        fcntl.flock(lock, fcntl.LOCK_UN)


if __name__ == '__main__':
    sys.exit(main())
