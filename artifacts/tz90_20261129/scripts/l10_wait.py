"""Work order #L-10 milestone waiter (run in the background; never a blocking sleep in the foreground).

  l10_wait.py [--timeout-min M] NAME...     exits 0 when every NAME has a terminal marker (done / failed / skipped),
                                           3 as soon as one of them failed or was skipped, 4 when M minutes passed
  l10_wait.py --until-file FILE             exits 0 when FILE exists, 4 when M minutes passed (default 600)

The markers are those of scripts/l10_driver.py (l10_state/steps/<name>.json).
"""
import argparse
import json
import sys
import time
from pathlib import Path

STEPS = Path('/home/ubuntu/yunpan/RSI-STAR/artifacts/tz90_20261129/scripts/l10_state/steps')


def state(name):
    path = STEPS / (name + '.json')
    try:
        return json.loads(path.read_text()) if path.is_file() else {}
    except ValueError:
        return {}


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('names', nargs='*')
    parser.add_argument('--until-file')
    parser.add_argument('--timeout-min', type=float, default=600.)
    a = parser.parse_args()
    deadline = time.time() + a.timeout_min * 60
    while time.time() < deadline:
        if a.until_file:
            if Path(a.until_file).exists():
                print('exists: %s (%s)' % (a.until_file, time.strftime('%T')), flush=True)
                return 0
        else:
            states = {name: state(name) for name in a.names}
            bad = [name for name, s in states.items() if s.get('status') in ('failed', 'skipped')]
            if bad:
                print('not done cleanly: %s (%s)' % (', '.join('%s=%s' % (n, states[n].get('status')) for n in bad), time.strftime('%T')), flush=True)
                for n in bad:
                    print('  %s: %s' % (n, states[n].get('reason', '')), flush=True)
                return 3
            if all(s.get('status') == 'done' for s in states.values()):
                print('all done: %s (%s)' % (', '.join(a.names), time.strftime('%T')), flush=True)
                return 0
        time.sleep(20.)
    print('timeout after %.0f minutes (%s)' % (a.timeout_min, time.strftime('%T')), flush=True)
    return 4


if __name__ == '__main__':
    sys.exit(main())
