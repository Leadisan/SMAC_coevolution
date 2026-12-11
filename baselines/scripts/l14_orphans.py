"""Work order #L-14: terminate SC2 processes left behind by a crashed launch_baseline run (this work order's only).
A crash of launch_baseline.py (e.g. an upstream error) leaves its SC2 children alive; the driver then waits for ever for an
empty machine. Every 20 s: every SC2 process carrying the L-14 marker whose parent is not a launch_baseline.py process is
sent SIGTERM and logged to l14_state/ORPHANS.jsonl."""
import json, os, signal, time
from pathlib import Path
STATE = Path('/home/ubuntu/yunpan/RSI-STAR/baselines/scripts/l14_state'); TAG = b'L14_TAG=l14_20261209'
def cmd(pid):
    try:
        return Path('/proc/%d/cmdline' % pid).read_bytes().replace(b'\0', b' ').decode('utf-8', 'replace')
    except OSError:
        return ''
while not (STATE / 'CLOSED').exists():
    for name in os.listdir('/proc'):
        if not name.isdigit():
            continue
        try:
            if not os.readlink('/proc/%s/exe' % name).endswith('SC2_x64') or TAG not in Path('/proc/%s/environ' % name).read_bytes():
                continue
            ppid = int(next(l.split()[1] for l in Path('/proc/%s/status' % name).read_text().splitlines() if l.startswith('PPid:')))
        except (OSError, StopIteration):
            continue
        if 'launch_baseline.py' not in cmd(ppid):
            try:
                os.kill(int(name), signal.SIGTERM)
                with (STATE / 'ORPHANS.jsonl').open('a') as h:
                    h.write(json.dumps(dict(time=time.strftime('%F %T'), pid=int(name), ppid=ppid)) + '\n')
            except OSError:
                pass
    time.sleep(20.)
