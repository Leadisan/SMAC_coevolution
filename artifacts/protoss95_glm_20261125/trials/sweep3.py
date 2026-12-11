"""Third search: combinations of the three forward-model settings that showed a consistent direction."""
import sweep2
import sweep_weights as W

CANDIDATES = [
    ('t9_hp10', [('fmt', '9'), ('p_f_hp', '1.0')]),
    ('t9_len64', [('fmt', '9'), ('p_f_len', '64')]),
    ('hp10_len64', [('p_f_hp', '1.0'), ('p_f_len', '64')]),
    ('t9_hp10_len64', [('fmt', '9'), ('p_f_hp', '1.0'), ('p_f_len', '64')]),
    ('t9_hp10_len48', [('fmt', '9'), ('p_f_hp', '1.0'), ('p_f_len', '48')]),
]

if __name__ == '__main__':
    import json, subprocess, time
    import lib
    import run as R
    results = lib.HERE / 'sweep3_results.jsonl'
    for tag, settings in CANDIDATES:
        arm = 's3_' + tag
        if results.exists() and arm in {json.loads(l)['arm'] for l in results.read_text().splitlines() if l.strip()}:
            continue
        started = time.time()
        R.register(arm, '../skills/support11.py', '|'.join(['hold=on'] + ['%s=%s' % kv for kv in settings]), sweep2.DEPS)
        with open(lib.HERE / ('run_%s.log' % arm), 'w') as log:
            subprocess.run(['./runall.sh', 'refl1,refl2,refl3', arm, '30', '1', '300'], stdout=log, stderr=subprocess.STDOUT)
            subprocess.run(['./runall.sh', 'dev1,dev2,dev3', arm, '30', '1', '200'], stdout=log, stderr=subprocess.STDOUT)
        row = dict(arm=arm, settings=dict(settings), seconds=round(time.time() - started), **W.compare(arm))
        with results.open('a') as f:
            f.write(json.dumps(row) + '\n')
        print('%-20s net %+4d (reflect %+d, natural %+d) p=%.2f  %d min' % (
            arm, row['net'], row['reflect']['net'], row['natural']['net'], row['p'], row['seconds'] // 60), flush=True)
