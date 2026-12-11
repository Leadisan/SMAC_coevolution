"""Work order #L-15 master driver: runs the plan one step at a time, resumable, in the background.

  l15_driver.py                 run every step of scripts/l15_plan.json that has not finished yet
  l15_driver.py --dry-run       check that every command expands completely, print the step order and exit
  l15_driver.py --only NAME     run one step (checks and markers as usual)

The plan is a JSON list of steps, re-read before every step, so later phases can be appended while it runs:

  {"name": "p2_mappo", "cmd": ["{PY}", "{BASE}/launch_baseline.py", ...], "cwd": "{ROOT}", "env": {"K": "V"},
   "sc2": true, "gpu": true, "max_h": 2.6, "timeout_min": 135, "requires": ["SMOKE_OK"], "on_fail": "continue",
   "after_stop": false}

  cmd          argv; the placeholders of expand() become paths (no environment variable is needed)
  cwd          working directory (default: the repository root)
  env          extra environment of this step, placeholders expanded (every step gets CUDA_VISIBLE_DEVICES=0;
               PYTHONPATH=<root> is set only where the step asks for it)
  sc2          the step drives SC2: the driver waits until no SC2 process is left on the machine
               (launch_baseline.py refuses to start otherwise, and two SC2 groups must never overlap)
  gpu          the step uses GPU 0: the driver waits until GPU 0 carries no compute process
  requires     marker files in l15_state that must exist, otherwise the step is skipped (recorded)
  max_h        optional: skip the step (recorded as skipped) once the work order has run this many hours
  timeout_min  optional: the step is terminated when it runs longer
  on_fail      "continue" (record the failure, go on) or "stop" (no further step starts)
  after_stop   true: the step also runs after the time guard set STOP (offline wrap-up only)

Before every step the driver honours the watchdog's STOP marker (no new phase after 4.0 h). Each step's status lives
in l15_state/steps/<name>.json, so a restarted driver never repeats a finished step. Only one driver can run at a time
(a lock file). Every step runs in its own process group and receives SIGTERM if the driver dies. After every step the
SC2 processes of this work order that were left behind are terminated (never those of other agents). While
l15_state/PLAN_OPEN exists the driver keeps waiting for more steps instead of exiting when the plan is complete.
"""
import argparse
import ctypes
import fcntl
import fnmatch
import json
import os
import signal
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path('/home/ubuntu/yunpan/RSI-STAR')
BASE = ROOT / 'baselines'
L15 = BASE / 'scripts'
STATE = L15 / 'l15_state'
STEPS = STATE / 'steps'
PLAN = L15 / 'l15_plan.json'
RUNS = BASE / 'runs/l15_protoss_v2_s101'
LOGS = RUNS / 'logs'
PY = str(BASE / '.venv-marl/bin/python')
COEV = ROOT / 'paper_coev'
RUNDIR = COEV / 'runs/v2_protoss_400k_s101'
QMIX_CKPT = BASE / 'runs/l14_protoss_400k_s101/qmix_s101/models/qmix_101/300558'
TAG = 'l15_20261210'
T0 = int(os.environ.get('L15_T0', 0))
TERMINAL = ('done', 'failed', 'skipped')


def elapsed():
    return int(time.time()) - T0


def hhmmss(seconds):
    return '%d:%02d:%02d' % (seconds // 3600, seconds // 60 % 60, seconds % 60)


def log(message):
    line = '%s +%s %s' % (time.strftime('%T'), hhmmss(elapsed()), message)
    print(line, flush=True)
    LOGS.mkdir(parents=True, exist_ok=True)
    with (LOGS / 'l15_driver.log').open('a') as handle:
        handle.write(line + '\n')


def expand(text):
    """Placeholders -> paths. All of them are defined here: nothing depends on an environment variable."""
    ckpt = STATE / 'mappo_ckpt.txt'
    for key, value in (('{PY}', PY), ('{ROOT}', str(ROOT)), ('{BASE}', str(BASE)), ('{RUNS}', str(RUNS)), ('{LOGS}', str(LOGS)),
                       ('{STATE}', str(STATE)), ('{COEV}', str(COEV)), ('{RUNDIR}', str(RUNDIR)), ('{PDIR}', str(RUNDIR / 'panels')),
                       ('{EDIR}', str(RUNS / 'panel_evals')), ('{QMIX_CKPT}', str(QMIX_CKPT)),
                       ('{MAPPO_CKPT}', ckpt.read_text().strip() if ckpt.is_file() else '')):
        text = text.replace(key, value)
    return text


def preflight(plan):
    """Every command must expand completely and start with an existing interpreter."""
    problems = []
    for step in plan:
        for part in step['cmd'] + [step.get('cwd', '')]:
            text = expand(str(part))
            if '{' in text or '}' in text:
                problems.append('%s: unresolved placeholder in %s' % (step['name'], text[:120]))
        if not Path(expand(step['cmd'][0])).is_file():
            problems.append('%s: interpreter missing: %s' % (step['name'], step['cmd'][0]))
    if problems:
        raise SystemExit('plan check failed:\n  ' + '\n  '.join(problems))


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
    return state is None or state.get('status') not in TERMINAL


def is_sc2(name):
    try:
        return os.readlink('/proc/%s/exe' % name).endswith('/SC2_x64')
    except OSError:
        return False


def sc2_count():
    return sum(1 for name in os.listdir('/proc') if name.isdigit() and is_sc2(name))


def gpu0_users():
    """Compute processes on the GPU with index 0 (-1 when nvidia-smi cannot tell)."""
    try:
        query = lambda text: subprocess.run(['nvidia-smi', text, '--format=csv,noheader'], capture_output=True, text=True, timeout=30).stdout   # noqa: E731
        uuid = next((line.split(',')[1].strip() for line in query('--query-gpu=index,uuid').splitlines() if line.split(',')[0].strip() == '0'), None)
        apps = query('--query-compute-apps=pid,gpu_uuid')
    except (OSError, subprocess.SubprocessError):
        return -1
    return -1 if uuid is None else len([line for line in apps.splitlines() if len(line.split(',')) >= 2 and line.split(',')[1].strip() == uuid])


def step_env(step):
    """No proxy, no API key / token; GPU 0 only; bytecode never written (nothing under paper_coev/ or repos/ changes)."""
    # PYTHONPATH is not set by default: the official baseline steps see exactly the modules they saw in #L-14.
    env = {k: v for k, v in os.environ.items() if k != 'PYTHONPATH' and not k.lower().endswith('_proxy') and not fnmatch.fnmatch(k.upper(), '*_API_KEY') and 'TOKEN' not in k.upper()}
    env.update(PYTHONDONTWRITEBYTECODE='1', L15_TAG=TAG, CUDA_VISIBLE_DEVICES='0')
    env.update({key: expand(str(value)) for key, value in step.get('env', {}).items()})
    return env


def pdeathsig():
    try:
        ctypes.CDLL('libc.so.6').prctl(1, signal.SIGTERM, 0, 0, 0)      # PR_SET_PDEATHSIG
    except OSError:
        pass


def interrupted(signum, frame):
    raise KeyboardInterrupt('signal %d' % signum)


def sweep_orphans():
    """After a step: SC2 processes of this work order that are still alive were left behind by a crash."""
    for sig in (signal.SIGTERM, signal.SIGKILL):
        left = []
        for name in os.listdir('/proc'):
            try:
                if not name.isdigit() or not is_sc2(name) or ('L15_TAG=' + TAG).encode() not in (Path('/proc') / name / 'environ').read_bytes():
                    continue
                left.append(int(name))
            except OSError:
                continue
        if not left:
            return
        for pid in left:
            log('SC2 %d of this work order left behind -> signal %d' % (pid, sig))
            try:
                os.kill(pid, sig)
            except OSError:
                pass
        time.sleep(10.)


def run_step(step):
    name = step['name']
    cmd = [expand(str(x)) for x in step['cmd']]
    cwd = Path(expand(step.get('cwd', str(ROOT))))
    (LOGS / 'steps').mkdir(parents=True, exist_ok=True)
    log_path = LOGS / 'steps' / (name + '.log')
    started = time.time()
    record(name, status='running', started=time.strftime('%F %T'), cmd=cmd, log=str(log_path))
    log('step %s start: %s' % (name, ' '.join(cmd)[:300]))
    with log_path.open('ab') as handle:
        child = subprocess.Popen(cmd, cwd=str(cwd), env=step_env(step), stdin=subprocess.DEVNULL, stdout=handle,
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
    sweep_orphans()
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
    preflight(plan)
    if a.dry_run:
        for step in plan:
            state = marker(step['name']) or {}
            flags = 'sc2=%-5s gpu=%-5s t=%-4s req=%s' % (step.get('sc2', False), step.get('gpu', False), step.get('timeout_min', '-'), ','.join(step.get('requires', [])) or '-')
            print('%-8s %-20s %s %s' % (state.get('status', '-'), step['name'], flags, ' '.join(step['cmd'])[:150]))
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
            missing = [m for m in step.get('requires', []) if not (STATE / m).is_file()]
            if missing:
                record(name, status='skipped', reason='requires %s missing' % ', '.join(missing))
                log('step %s SKIPPED: %s missing' % (name, ', '.join(missing)))
                continue
            max_h = step.get('max_h')
            if max_h is not None and elapsed() >= max_h * 3600:
                record(name, status='skipped', reason='time: %.2f h >= %.2f h' % (elapsed() / 3600, max_h))
                log('step %s SKIPPED: elapsed %.2f h, limit %.2f h' % (name, elapsed() / 3600, max_h))
                continue
            waited = 0
            while (step.get('sc2') and sc2_count() > 0) or (step.get('gpu') and gpu0_users() != 0):
                if waited == 0:
                    log('step %s waits for resources (SC2 %d, GPU 0 users %d)' % (name, sc2_count(), gpu0_users()))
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
