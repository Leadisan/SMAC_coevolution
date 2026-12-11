"""Work order #L-11, phase C/D decisions, written as code so that the rules of the work order are applied literally.

  l11_plan_c.py    reads the phase-B table, keeps the single factors with a positive net gain, derives the phase-C arms
                   (at most 4) and inserts their evaluation steps into scripts/l11_plan.json -> l11_state/phase_c.json
  l11_select.py    picks the unique frozen winner BEST_T_V3 from every phase B + C arm -> l11_state/frozen_winner.json

Phase-C rules (work order): combination 1 = all single factors whose 600-game net gain is > 0 (run only if that
combination is not already one of the phase-B arms); combinations 2-3 = save_hp 18 and 26 with that positive
combination, only if save_marine was positive; combination 4 = firstkill + med_prio if both are non-negative and that
pair was not run on its own.
Selection rule: highest number of wins out of 600; ties broken by the Medivac-mirror win rate, then by fewer switches.
An arm that fails the no-Medivac zero-interference check is not eligible. A winner is frozen only if it has strictly
more than 530 wins; otherwise the file records "no winner" and phase D touches nothing.
"""
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import l11_common as c   # noqa: E402

TZ = c.TZ
STATE = TZ / 'scripts/l11_state'
PARTS = STATE / 'parts'
PLAN = TZ / 'scripts/l11_plan.json'
FACTOR_SWITCH = dict(firstkill='firstkill', save='save_marine', med='med_prio', cohere='spread_cohere')


def variant(switches, save_hp=None):
    items = []
    if 'firstkill' in switches:
        items.append('firstkill=on')
    if 'save_marine' in switches:
        items.append('save_marine=on')
        if save_hp is not None and float(save_hp) != 22.0:
            items.append('save_hp=%g' % save_hp)
    if 'med_prio' in switches:
        items.append('med_prio=marine_save')
    if 'spread_cohere' in switches:
        items.append('spread_cohere=on')
    return 't_v3:' + ','.join(items)


def plan_c():
    data = json.loads((PARTS / 'b_tables.json').read_text())
    arms = {row['tag']: row for row in data['arms']}
    if set(tag for tag, _ in c.L11_B_ARMS) - set(arms):
        raise SystemExit('phase B is not complete: %s missing' % sorted(set(tag for tag, _ in c.L11_B_ARMS) - set(arms)))
    net = {factor: arms[tag]['all']['pair']['net'] for tag, factor in c.FACTOR_OF.items()}
    positive = [f for f in ('firstkill', 'save', 'med', 'cohere') if net[f] > 0]
    switches = {FACTOR_SWITCH[f] for f in positive}
    known = {tag: c.switches(arm) for tag, arm in c.L11_B_ARMS}
    combos, skipped = [], []
    if switches:
        if any(sw == switches for sw in known.values()):
            skipped.append('l11_pos_combo: the positive combination is already a phase-B arm (%s)' % [t for t, sw in known.items() if sw == switches][0])
        else:
            combos.append(('l11_pos_combo', variant(switches), 'all positive single factors: %s' % positive))
        if 'save' in positive:
            combos.append(('l11_pos_hp18', variant(switches, save_hp=18), 'positive combination with save_hp=18'))
            combos.append(('l11_pos_hp26', variant(switches, save_hp=26), 'positive combination with save_hp=26'))
    if net['firstkill'] >= 0 and net['med'] >= 0:
        pair = {'firstkill', 'med_prio'}
        if any(sw == pair for sw in known.values()) or any(c.switches(arm) == pair for _, arm, _ in combos):
            skipped.append('l11_fk_med: firstkill + med_prio was already run on its own')
        else:
            combos.append(('l11_fk_med', variant(pair), 'firstkill + med_prio (both non-negative)'))
    assert len(combos) <= 4
    plan = json.loads(PLAN.read_text())
    names = {step['name'] for step in plan}
    anchor = next(i for i, step in enumerate(plan) if step['name'] == 'c_plan') + 1
    new = []
    for tag, arm, why in combos:
        for split in c.SPLITS:
            name = 'c_%s_%s' % (tag[4:], split)
            if name not in names:
                new.append(dict(name=name, cmd=['bash', 'scripts/l11_eval.sh', tag, split, '300', '20', arm], sc2=True, timeout_min=12, on_fail='continue'))
    plan[anchor:anchor] = new
    PLAN.write_text(json.dumps(plan, indent=1, ensure_ascii=False) + '\n')
    record = dict(single_factor_net=net, positive_factors=positive, arms=[dict(tag=t, arm=a, why=w, switches=sorted(c.switches(a))) for t, a, w in combos],
                  skipped=skipped, steps_inserted=[s['name'] for s in new])
    (STATE / 'phase_c.json').write_text(json.dumps(record, indent=1, ensure_ascii=False) + '\n')
    print(json.dumps(record, ensure_ascii=False))
    return 0


def select():
    rows = list(json.loads((PARTS / 'b_tables.json').read_text())['arms'])
    extra = PARTS / 'c_tables.json'
    if extra.is_file():
        rows += json.loads(extra.read_text())['arms']
    eligible = [r for r in rows if r['quiet_passed']]
    ranking = sorted(eligible, key=lambda r: (-r['all']['pair']['cand_wins'], -r['medivac']['pair']['cand_wins'], len(r['switches'])))
    best = ranking[0] if ranking else None
    winner = best if best and best['all']['pair']['cand_wins'] > 530 else None
    record = dict(
        winner=None if winner is None else dict(tag=winner['tag'], arm=winner['arm'], switches=winner['switches'], wins=winner['all']['pair']['cand_wins'], wilson95=winner['all']['wilson95'],
                                               medivac_wins=winner['medivac']['pair']['cand_wins'], note='frozen on the development set before t_val was touched'),
        rule='highest wins of 600; ties: Medivac-mirror wins, then fewer switches; zero-interference required; strictly > 530 to freeze',
        ranking=[dict(tag=r['tag'], arm=r['arm'], wins=r['all']['pair']['cand_wins'], medivac_wins=r['medivac']['pair']['cand_wins'], net=r['all']['pair']['net'],
                      p=r['all']['pair']['p'], switches=len(r['switches'])) for r in ranking],
        not_eligible=[dict(tag=r['tag'], no_medivac=r['no_medivac']) for r in rows if not r['quiet_passed']])
    (STATE / 'frozen_winner.json').write_text(json.dumps(record, indent=1, ensure_ascii=False) + '\n')
    print(json.dumps(dict(winner=record['winner'], ranking=record['ranking'], not_eligible=[r['tag'] for r in record['not_eligible']]), ensure_ascii=False))
    return 0


if __name__ == '__main__':
    sys.exit(plan_c() if sys.argv[1] == 'plan' else select())
