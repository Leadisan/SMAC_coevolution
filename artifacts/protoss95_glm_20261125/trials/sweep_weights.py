"""One-factor paired search over the scoring weights of the contact controller and the forward model.

Every candidate differs from arm hold_combat by one setting. Each is played on the reflect panels
refl1-3 (900 games) and the natural panels dev1-3 (600 games) and compared game by game with hold_combat.
Results are appended to sweep_results.jsonl, one JSON object per candidate, so the search can be read while it runs.
"""
import json
import math
import subprocess
import sys
import time
from pathlib import Path

import lib

HERE = lib.HERE
PANELS = (('refl1', 300), ('refl2', 300), ('refl3', 300), ('dev1', 200), ('dev2', 200), ('dev3', 200))
DEPS = ['../skills/support9.py', '../skills/muster6.py', '../skills/support.py', '../skills/muster3.py', '../skills/fm/policy_fm2.py',
        '../skills/fm/combat_glm.cpp', '../skills/fm/combat_glm.so', '../team_tactics/split_muster_v4.py', '../team_tactics/staged_v4.py',
        '../team_tactics/policy_param.py', '../team_tactics/muster2.py', '../team_tactics/staged.py', '../team_tactics/rotation.py',
        '../team_tactics/policy.py', '../skills/opening_config.py']
CANDIDATES = [('fmt', '6'), ('fmt', '9'), ('fmt', '18'), ('fmt', '25'),
              ('p_gap', '0.4'), ('p_gap', '1.6'), ('p_illegal', '0.4'), ('p_illegal', '0.9'), ('p_unready', '0.6'), ('p_unready', '0.9'),
              ('p_val_colossus', '1.3'), ('p_val_colossus', '2.5'), ('p_val_stalker', '0.9'), ('p_val_stalker', '1.5'),
              ('p_prior', '1.0'), ('p_prior', '1.4'), ('p_splash', '0.3'), ('p_splash', '1.0'),
              ('p_zealot_distance', '0.15'), ('p_zealot_distance', '0.6'), ('p_overkill', '0.7'), ('p_overkill', '1.3'),
              ('p_approach_focus', '0.8'), ('p_approach_focus', '2.4'),
              ('p_f_hp', '0.6'), ('p_f_hp', '1.0'), ('p_f_shots', '0.2'), ('p_f_shots', '0.55'), ('p_f_change', '1.0'), ('p_f_change', '2.6')]


def signp(k, n):
    return min(1.0, 2 * sum(math.comb(n, j) for j in range(min(k, n - k) + 1)) / 2 ** n) if n else 1.0


def won(g):
    return g['outcome'] == 'win'


def compare(arm):
    out = {}
    total_r = total_l = 0
    for group, panels in (('reflect', PANELS[:3]), ('natural', PANELS[3:])):
        resc = lost = 0
        for split, count in panels:
            base = {g['index']: g for g in lib.panel(split, 'hold_combat')}
            for g in lib.panel(split, arm):
                b = base.get(g['index'])
                if b is None:
                    continue
                resc += won(g) and not won(b)
                lost += not won(g) and won(b)
        out[group] = dict(rescued=resc, lost=lost, net=resc - lost)
        total_r += resc
        total_l += lost
    out['net'] = total_r - total_l
    out['p'] = round(signp(min(total_r, total_l), total_r + total_l), 3)
    return out


def main(candidates):
    import run as R
    results = HERE / 'sweep_results.jsonl'
    done = set()
    if results.exists():
        done = {json.loads(line)['arm'] for line in results.read_text().splitlines() if line.strip()}
    for key, value in candidates:
        arm = 'sw_%s_%s' % (key.replace('p_', ''), value.replace('.', 'p'))
        if arm in done:
            continue
        started = time.time()
        R.register(arm, '../skills/support9.py', 'hold=on|%s=%s' % (key, value), DEPS)
        with open(HERE / ('run_%s.log' % arm), 'w') as log:
            subprocess.run(['./runall.sh', 'refl1,refl2,refl3', arm, '30', '1', '300'], stdout=log, stderr=subprocess.STDOUT)
            subprocess.run(['./runall.sh', 'dev1,dev2,dev3', arm, '30', '1', '200'], stdout=log, stderr=subprocess.STDOUT)
        row = dict(arm=arm, key=key, value=value, seconds=round(time.time() - started), **compare(arm))
        with results.open('a') as f:
            f.write(json.dumps(row) + '\n')
        print('%-26s net %+4d (reflect %+d, natural %+d) p=%.2f  %d min' % (
            arm, row['net'], row['reflect']['net'], row['natural']['net'], row['p'], row['seconds'] // 60), flush=True)


if __name__ == '__main__':
    main(CANDIDATES)
