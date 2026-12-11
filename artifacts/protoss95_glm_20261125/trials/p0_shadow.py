"""Pre-flight check without playing: run the contract and K0 along recorded games and exercise every code path.

  p0_shadow.py <arm> <first> <last> [--live]
Along the recorded games the executor's orders are NOT executed (the game follows what was recorded), so arrivals,
exits and violation counts are not meaningful; what is checked is that every beat of every game goes through the
whole state machine without an exception and that the per-beat record can be serialised. With --live the same is
done on games that were played with the skill on (their record already contains the contract's telemetry).
"""
import collections
import json
import sys
from pathlib import Path

import lib
sys.path.insert(0, str(Path(__file__).resolve().parent.parent / 'skills'))
from p0_intercept import P0InterceptContract, VIOLATIONS, observe_row, observe
from p0_intercept_k0 import k0

state = dict(games=0, beats=0, starts=0, exits=collections.Counter(), viol=collections.Counter(), engage=0, reach=0, behind=0, past=0)


def run(view_fn, rows, actions):
    c = P0InterceptContract()
    for row in rows:
        view = view_fn(row)
        out = c.step(view, actions(row), k0)
        json.dumps(out['info'])
        c.remember(view)
        info = out['info']
        state['beats'] += 1
        state['starts'] += 's0' in info
        if info.get('rea'):
            state['exits'][info['rea']] += 1
    for r in c.finished:
        state['viol'].update({k: r['viol'][k] for k in VIOLATIONS})
        state['engage'] += r['engage']
        state['reach'] += r['reach'] is not None
        state['past'] += r['passed']


def main():
    arm, first, last = sys.argv[1], int(sys.argv[2]), int(sys.argv[3])
    live = '--live' in sys.argv
    for i in range(first, last + 1):
        g = lib.game('sh1', arm, i)
        if live:
            run(observe_row, g['rows'], lambda row: row['actions'])
        else:
            run(observe_row, g['rows'], lambda row: row['actions'])
        state['games'] += 1
    print('shadow: %d games, %d beats, no exception; starts %d; exits %s; violations %s; (arrival and exit figures are not meaningful on a recorded path)'
          % (state['games'], state['beats'], state['starts'], dict(state['exits']), [state['viol'][k] for k in VIOLATIONS]))


if __name__ == '__main__':
    main()
