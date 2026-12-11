"""Logic test of the orchestrator watchdog's sweep, without SC2.

  rlv3_watchdog_test.py

Through the real Watchdog.spawn a child is started that leaves a `sleep` behind in its process group and exits;
an unrelated `sleep` is started in a session of its own. The watchdog is then told that both are SC2 processes
and runs its cleanup. The stray in the child's group must be terminated and the unrelated one must survive.
Exit status 0 only in that case.
"""
import importlib.util
import os
import subprocess
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
LOG = HERE / 'watchdog_test.log'
spec = importlib.util.spec_from_file_location('rlv3_orchestrator', HERE / 'rlv3_orchestrator.py')
orch = importlib.util.module_from_spec(spec)
spec.loader.exec_module(orch)


def alive(pid):
    return Path('/proc/%d' % pid).exists()


def main():
    LOG.write_text('')
    with orch.Watchdog() as dog:
        child = dog.spawn([sys.executable, '-c', "import subprocess; print(subprocess.Popen(['sleep', '300']).pid, flush=True)"],
                          LOG, dict(os.environ))
        child.wait()
        stray = int(LOG.read_text().split()[-1])
        foreign = subprocess.Popen(['sleep', '300'], start_new_session=True)
        both = (stray, foreign.pid)
        orch.sc2_pids = lambda owner=None: sorted(pid for pid in both if alive(pid))
    os.system('ps -o pid,pgid,sid,comm -p %d,%d,%d 2>/dev/null | tail -n +2' % (child.pid, stray, foreign.pid) if alive(child.pid) else
              'ps -o pid,pgid,sid,comm -p %d,%d | tail -n +2' % (stray, foreign.pid))
    print('child %d | stray %d | unrelated %d' % (child.pid, stray, foreign.pid))
    print('swept %s | left alone %s' % (dog.swept, dog.foreign))
    ok = not alive(stray) and alive(foreign.pid) and dog.swept == [stray] and dog.foreign == [foreign.pid]
    print('stray alive: %s | unrelated alive: %s' % (alive(stray), alive(foreign.pid)))
    if alive(foreign.pid):
        foreign.kill()
        foreign.wait()
    print('verdict:', 'PASS' if ok else 'FAIL')
    return 0 if ok else 1


if __name__ == '__main__':
    sys.exit(main())
