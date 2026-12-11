"""Work order #L-10: the two hard gates of phases 0 and 1.

  l10_gates.py history        --k0 DIR --out FILE.json      (K0, P0) on the 600 development openings against the
                                                            historical BEST_Z_EXPERT records: 600/600 game by game
  l10_gates.py nointerference --k0 DIR --k1 DIR --out FILE.json
                                                            the games without a Baneling in our roster can never open
                                                            an option window, so K1 must act exactly like K0 there
DIR is a block directory written by l10_collect.py (slice directories below it). Games are matched by sc2_seed:
z_dev seeds 314000000..314000299 are runs/z_dev/z_v1_clean_fm48/<seed-314000000>, z_dev2 seeds 314100000..314100299
are runs/z_dev2/z_v1_clean_fm48/<seed-314100000>. Exit status 0 only when the gate holds.
"""
import argparse
import json
import sys
from pathlib import Path

TZ = Path('/home/ubuntu/yunpan/RSI-STAR/artifacts/tz90_20261129')
MAX_HP = {'Zergling': 35., 'Hydralisk': 90., 'Baneling': 30.}      # terminal_hp ratios are HP left over the roster's total maximum HP


def load(root):
    games = {}
    for path in sorted(Path(root).glob('*/[0-9][0-9][0-9][0-9][0-9]_[0-9][0-9][0-9]/result.json')):
        rec = json.loads(path.read_text())
        if rec['sc2_seed'] in games:
            raise SystemExit('seed %d played twice under %s' % (rec['sc2_seed'], root))
        games[rec['sc2_seed']] = rec
    return games


def history(seed):
    split, index = ('z_dev', seed - 314000000) if 314000000 <= seed < 314100000 else ('z_dev2', seed - 314100000)
    path = TZ / 'runs' / split / 'z_v1_clean_fm48' / ('%04d' % index) / 'result.json'
    return split, (json.loads(path.read_text()) if path.is_file() else None)


def gate_history(a):
    k0 = load(a.k0)
    mismatches, checked, hp_checked, hp_mismatch = [], 0, 0, 0
    for seed, rec in sorted(k0.items()):
        split, h = history(seed)
        if h is None:
            mismatches.append('%d: no historical record' % seed)
            continue
        checked += 1
        if rec['outcome'] != h['outcome'] or rec['episode_steps'] != h['steps']:
            mismatches.append('%s/%04d: K0 %s in %d beats, history %s in %d' % (split, seed - (314000000 if split == 'z_dev' else 314100000), rec['outcome'], rec['episode_steps'], h['outcome'], h['steps']))
        roster_hp = sum(MAX_HP[name] * n for name, n in h['init_roster'].items())
        if rec.get('terminal_hp'):
            hp_checked += 1
            if abs(rec['terminal_hp']['ally_hp_ratio'] * roster_hp - h['ally_hp_left']) > 1.0:
                hp_mismatch += 1
                mismatches.append('%s/%04d: ally HP left %.1f, history %.1f' % (split, seed, rec['terminal_hp']['ally_hp_ratio'] * roster_hp, h['ally_hp_left']))
    expected = 600
    wins = sum(r['outcome'] == 'win' for r in k0.values())
    ok = not mismatches and len(k0) == expected and checked == expected
    report = dict(gate='(K0,P0) equals BEST_Z_EXPERT history game by game', passed=ok, games=len(k0), checked=checked, wins=wins,
                  z_dev_wins=sum(r['outcome'] == 'win' for s, r in k0.items() if s < 314100000), z_dev2_wins=sum(r['outcome'] == 'win' for s, r in k0.items() if s >= 314100000),
                  historical_wins=401, mismatches=mismatches, terminal_hp_compared=hp_checked, terminal_hp_mismatches=hp_mismatch,
                  provenance={k: sorted({json.dumps(r.get(k), sort_keys=True) for r in k0.values()}) for k in ('library', 'training_seed', 'schedule_sha256', 'manifest_sha256', 'model_sha256')})
    Path(a.out).write_text(json.dumps(report, indent=1) + '\n')
    print(json.dumps({k: report[k] for k in ('passed', 'games', 'checked', 'wins', 'z_dev_wins', 'z_dev2_wins', 'terminal_hp_compared', 'terminal_hp_mismatches')}))
    for line in mismatches[:10]:
        print('  MISMATCH ' + line)
    return 0 if ok else 1


def gate_nointerference(a):
    k0, k1 = load(a.k0), load(a.k1)
    shared = sorted(set(k0) & set(k1))
    quiet = [s for s in shared if k0[s]['opening_cell'].endswith('no_baneling')]        # cells are compact|no_baneling / spread|no_baneling
    bane = [s for s in shared if not k0[s]['opening_cell'].endswith('no_baneling')]
    changed = [s for s in quiet if any(k0[s][f] != k1[s][f] for f in ('actions_sha256', 'outcome', 'episode_steps', 'initial_state_sha256'))]
    windows_quiet = sum(bool(k1[s]['active_windows']) for s in quiet)
    ok = not changed and not windows_quiet and len(quiet) == 367 and len(shared) == 600
    report = dict(gate='K1 equals K0 on every game without a Baneling in our roster', passed=ok, compared=len(shared), no_baneling_games=len(quiet),
                  changed_seeds=changed, windows_opened_in_no_baneling_games=windows_quiet,
                  baneling_games=len(bane), baneling_wins=dict(K0=sum(k0[s]['outcome'] == 'win' for s in bane), K1=sum(k1[s]['outcome'] == 'win' for s in bane)),
                  all_games_wins=dict(K0=sum(k0[s]['outcome'] == 'win' for s in shared), K1=sum(k1[s]['outcome'] == 'win' for s in shared)),
                  provenance={side: {k: sorted({json.dumps(g[s].get(k), sort_keys=True) for s in shared}) for k in ('library', 'training_seed', 'schedule_sha256', 'manifest_sha256', 'source_sha256', 'model_sha256')} for side, g in (('K0', k0), ('K1', k1))})
    Path(a.out).write_text(json.dumps(report, indent=1) + '\n')
    print(json.dumps({k: report[k] for k in ('passed', 'compared', 'no_baneling_games', 'windows_opened_in_no_baneling_games', 'baneling_games', 'baneling_wins', 'all_games_wins')}))
    for seed in changed[:10]:
        print('  CHANGED seed %d' % seed)
    return 0 if ok else 1


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('gate', choices=('history', 'nointerference'))
    parser.add_argument('--k0', required=True)
    parser.add_argument('--k1')
    parser.add_argument('--out', required=True)
    args = parser.parse_args()
    sys.exit(gate_history(args) if args.gate == 'history' else gate_nointerference(args))
