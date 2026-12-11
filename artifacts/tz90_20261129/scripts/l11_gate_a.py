"""Work order #L-11, phase A: the read-only verification and the native all-off 0-diff gate.

  l11_gate_a.py verify          DELIVERY_G10.json files + 66 protected sources + sealed-panel stat -> l11_state/baseline.json
  l11_gate_a.py gate            runs/t_dev/l11_off_gate (t_v3: all off, 20 games) against t_v2_conf_nofm: 20/20

The gate compares outcome, steps, both sides' remaining HP and unit counts with the historical baseline records, and
the per-beat command arrays with the L-9 traces of the same baseline policy. Exit status 0 only when all 20 agree
(rescued = 0, lost = 0, no game changed in any compared field).
"""
import hashlib
import json
import os
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import l11_common as c   # noqa: E402

TZ = c.TZ
RS = TZ.parents[1]
S = RS / 'artifacts/protoss95_glm_20261125'
STATE = TZ / 'scripts/l11_state'
SEALED = [TZ / 'manifests' / ('%s.json' % n) for n in ('z_val', 'z_formal_1', 'z_formal_2', 'z_formal_3', 't_formal_1', 't_formal_2', 't_formal_3')] + \
         [S / 'trials/manifests' / ('%s.json' % n) for n in ('sh2', 'big1', 'big2', 'big3')]
SEALED_DIRS = [p for p in (TZ / 'runs').glob('*formal*')] + [S / 'trials/games/sh2'] + [p for p in (S / 'trials/games').glob('big*')]


def sha256(path):
    digest = hashlib.sha256()
    with open(path, 'rb') as handle:
        for chunk in iter(lambda: handle.read(1 << 20), b''):
            digest.update(chunk)
    return digest.hexdigest()


def stat_state():
    out = {}
    files = [p for p in SEALED if p.exists()]
    for top in SEALED_DIRS:
        files += [p for p in top.rglob('*') if p.is_file()] if top.is_dir() else ([top] if top.exists() else [])
    for p in sorted(set(files)):
        st = p.stat()
        out[str(p)] = [st.st_size, st.st_mtime_ns, st.st_ctime_ns]
    return out


def sources():
    receipt = json.loads((TZ / 'terran/DELIVERY_G10.json').read_text())
    g10 = [f['path'] for f in receipt['files'] if not (TZ / 'terran' / f['path']).is_file() or sha256(TZ / 'terran' / f['path']) != f['sha256']]
    record = json.loads((TZ / 'terran/g10_logs/sources_after.json').read_text())
    protected = [name for name, digest in record['after']['protected'].items() if not (RS / name).is_file() or sha256(RS / name) != digest]
    extra = [name for group, table in record['after'].items() if group != 'protected' for name, digest in table.items()
             if not (RS / name).is_file() or sha256(RS / name) != digest]
    return g10, protected, extra, len(record['after']['protected'])


def verify():
    STATE.mkdir(parents=True, exist_ok=True)
    g10, protected, extra, checked = sources()
    stale = sorted(p.name for split in ('t_dev', 't_dev2', 't_val') if (TZ / 'runs' / split).is_dir() for p in (TZ / 'runs' / split).iterdir() if p.name.startswith('l11_'))
    base = dict(time=time.strftime('%F %T'), g10_receipt_files=len(json.loads((TZ / 'terran/DELIVERY_G10.json').read_text())['files']), g10_receipt_mismatch=g10,
                protected_checked=checked, protected_mismatch=protected, extra_mismatch=extra, extra_checked=sum(len(t) for g, t in record_tables().items() if g != 'protected'),
                sealed_stat=stat_state(), root_free_bytes=os.statvfs('/').f_bavail * os.statvfs('/').f_frsize, data_free_bytes=os.statvfs(str(RS)).f_bavail * os.statvfs(str(RS)).f_frsize,
                existing_l11_tags=stale, t_val_result_tags=sorted(p.name for p in (TZ / 'runs/t_val').iterdir()) if (TZ / 'runs/t_val').is_dir() else [],
                t_val_manifest_sha256=sha256(TZ / 'manifests/t_val.json'), terran_dir=sorted(p.name for p in (TZ / 'terran').iterdir()))
    (STATE / 'baseline.json').write_text(json.dumps(base, indent=1) + '\n')
    print(json.dumps({k: base[k] for k in ('g10_receipt_files', 'g10_receipt_mismatch', 'protected_checked', 'protected_mismatch', 'extra_checked', 'extra_mismatch', 'existing_l11_tags', 't_val_result_tags')}))
    ok = not (g10 or protected or extra or stale)
    return 0 if ok else 1


def record_tables():
    return json.loads((TZ / 'terran/g10_logs/sources_after.json').read_text())['after']


def gate():
    count = 20
    cand = c.load('l11_off_gate', 't_dev', count)
    problems = []
    if len(cand) != count:
        problems.append('%d of %d games present' % (len(cand), count))
    rescued = lost = action_diff = 0
    for i in range(count):
        if i not in cand:
            continue
        base = json.loads((TZ / 'runs/t_dev' / c.BASE / ('%04d' % i) / 'result.json').read_text())
        if cand[i].get('arm') != 't_v3:':
            problems.append('%04d: arm %r' % (i, cand[i].get('arm')))
        if cand[i]['outcome'] == 'win' and base['outcome'] != 'win':
            rescued += 1
        elif base['outcome'] == 'win' and cand[i]['outcome'] != 'win':
            lost += 1
        if not c.same_game(cand[i], base):
            problems.append('%04d: t_v3 all-off %s/%d beats/HP %.1f vs %.1f, baseline %s/%d/%.1f vs %.1f' % (
                i, cand[i]['outcome'], cand[i]['steps'], cand[i]['ally_hp_left'], cand[i]['enemy_hp_left'], base['outcome'], base['steps'], base['ally_hp_left'], base['enemy_hp_left']))
        trace_base = json.loads((TZ / 'runs/t_dev' / c.BASE_TRACE / ('%04d' % i) / 'result.json').read_text())
        if not c.same_game(trace_base, base):
            problems.append('%04d: the L-9 baseline trace does not match the historical record' % i)
        if c.acts('l11_off_gate', 't_dev', i) != c.acts(c.BASE_TRACE, 't_dev', i):
            action_diff += 1
            problems.append('%04d: commands differ from the baseline trace' % i)
        if cand[i].get('errors'):
            problems.append('%04d: run_eval recorded %r errors' % (i, cand[i]['errors']))
    report = dict(gate='t_v3 all-off equals t_v2_conf_nofm on t_dev games 0..19', passed=not problems, games=len(cand), rescued=rescued, lost=lost,
                  action_identical=count - action_diff, problems=problems, time=time.strftime('%F %T'))
    (STATE / 'parts/gate_a.json').write_text(json.dumps(report, indent=1) + '\n')
    print(json.dumps(report))
    return 0 if not problems else 1


if __name__ == '__main__':
    sys.exit(verify() if sys.argv[1] == 'verify' else gate())
