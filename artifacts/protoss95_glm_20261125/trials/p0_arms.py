"""(Re)register P0/K0 arms from the current files, on top of the frozen deployment G's own source list.

  p0_arms.py <name> [<name> ...]            the name must contain _off or _on (anything else is rejected)
Every arm = the module skills/p0_intercept_k0.py with G's variant plus p0=off/on, and G's 128 sources plus the two new files.
Delete the arm's games before re-registering after a code change: games played by an older file version are not comparable.
"""
import sys
from pathlib import Path

import run

n = run.n
G = 'hold=on|p_f_len=64|enroute=always|hold_muster=on|contact=1|combat=kite'


def register(name):
    flag = 'off' if '_off' in name else 'on' if '_on' in name else None
    if flag is None:
        raise SystemExit('arm name must contain _off or _on: ' + name)
    base = n.read(n.arm_path('k_kiteafter'))
    assert base['variant'] == G
    sources = dict(base['sources'])
    for p in ('../skills/p0_intercept_k0.py', '../skills/p0_intercept.py'):
        sources.update(n.frozen(Path(p).resolve()))
    path = n.arm_path(name)
    if path.exists():
        path.unlink()
    n.write(path, dict(module='artifacts/protoss95_glm_20261125/skills/p0_intercept_k0.py', variant=G + '|p0=' + flag, sources=sources))
    n.verify(sources)
    print('registered', name, '|', G + '|p0=' + flag, '|', len(sources), 'sources')


if __name__ == '__main__':
    for name in sys.argv[1:]:
        register(name)
