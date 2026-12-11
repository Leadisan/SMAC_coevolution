"""Second search: forward-model forecast length and combinations of the positive one-factor settings.

Same protocol as sweep_weights.py (paired with hold_combat on refl1-3 and dev1-3); results go to sweep2_results.jsonl.
"""
import json
import subprocess
import sys
import time

import lib
import sweep_weights as W

DEPS = [d for d in W.DEPS if d not in ('../skills/support9.py', '../skills/muster6.py', '../skills/fm/policy_fm2.py', '../skills/fm/combat_glm.cpp', '../skills/fm/combat_glm.so')] + [
    '../skills/support11.py', '../skills/muster7.py', '../skills/fm/policy_fm3.py', '../skills/fm/combat_glm2.cpp', '../skills/fm/combat_glm2.so']
CANDIDATES = [
    ('len16', [('p_f_len', '16')]), ('len48', [('p_f_len', '48')]), ('len64', [('p_f_len', '64')]), ('len96', [('p_f_len', '96')]),
    ('t8', [('fmt', '8')]),
    ('t8_gap16', [('fmt', '8'), ('p_gap', '1.6')]),
    ('t8_gap16_il4', [('fmt', '8'), ('p_gap', '1.6'), ('p_illegal', '0.4')]),
    ('gap16_il4', [('p_gap', '1.6'), ('p_illegal', '0.4')]),
]


def main(candidates):
    import run as R
    results = lib.HERE / 'sweep2_results.jsonl'
    done = set()
    if results.exists():
        done = {json.loads(line)['arm'] for line in results.read_text().splitlines() if line.strip()}
    for tag, settings in candidates:
        arm = 's2_' + tag
        if arm in done:
            continue
        started = time.time()
        R.register(arm, '../skills/support11.py', '|'.join(['hold=on'] + ['%s=%s' % kv for kv in settings]), DEPS)
        with open(lib.HERE / ('run_%s.log' % arm), 'w') as log:
            subprocess.run(['./runall.sh', 'refl1,refl2,refl3', arm, '30', '1', '300'], stdout=log, stderr=subprocess.STDOUT)
            subprocess.run(['./runall.sh', 'dev1,dev2,dev3', arm, '30', '1', '200'], stdout=log, stderr=subprocess.STDOUT)
        row = dict(arm=arm, settings=dict(settings), seconds=round(time.time() - started), **W.compare(arm))
        with results.open('a') as f:
            f.write(json.dumps(row) + '\n')
        print('%-18s net %+4d (reflect %+d, natural %+d) p=%.2f  %d min' % (
            arm, row['net'], row['reflect']['net'], row['natural']['net'], row['p'], row['seconds'] // 60), flush=True)


if __name__ == '__main__':
    main(CANDIDATES[1:] if len(sys.argv) > 1 else CANDIDATES)
