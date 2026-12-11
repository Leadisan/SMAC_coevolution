"""Play selected games of one arm through the frozen runner (run.py play only takes a range of indices).

  p0_run.py <arm> <workers> <split:index> [<split:index> ...]
    or   p0_run.py <arm> <workers> <split:first-last> ...

Each game lands in the usual place, games/<split>/<arm>/<index>, with the frozen runner's trace and result files.
"""
import sys
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.dont_write_bytecode = True
sys.path.insert(0, str(HERE))
import run  # noqa: E402


def parse(items):
    out = []
    for item in items:
        split, _, span = item.partition(':')
        lo, _, hi = span.partition('-')
        out += [(split, int(i)) for i in range(int(lo), int(hi or lo) + 1)]
    return out


def main(arm, workers, items):
    run.n.verify(run.n.read(run.n.arm_path(arm))['sources'])
    jobs = [(split, arm, index) for split, index in parse(items)
            if not (run.n.home(split, arm, index) / 'complete.json').is_file()]
    print('pending', len(jobs), flush=True)
    groups = [jobs[i:i + 5] for i in range(0, len(jobs), 5)]
    if groups:
        with ProcessPoolExecutor(min(workers, len(groups))) as pool:
            for f in as_completed([pool.submit(run.batch, chunk) for chunk in groups]):
                f.result()
    left = [j[:2] for j in jobs if not (run.n.home(j[0], j[2], arm, j[1]) / 'complete.json').is_file()] if False else [
        (split, index) for split, index in parse(items) if not (run.n.home(split, arm, index) / 'complete.json').is_file()]
    print('incomplete', len(left), left[:5])


if __name__ == '__main__':
    main(sys.argv[1], int(sys.argv[2]), sys.argv[3:])
