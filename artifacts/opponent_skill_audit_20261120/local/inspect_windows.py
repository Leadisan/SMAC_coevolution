"""Review first contact, isolated engagements and target concentration in frozen SC2 games.

From RSI-STAR: SMAC_skills/sc2_skill_adapter/.venv/bin/python artifacts/opponent_skill_audit_20261120/local/inspect_windows.py
"""
from collections import Counter
import hashlib
import json
from pathlib import Path
import sys

HERE = Path(__file__).resolve().parent
ART = HERE.parents[1]
ORIGINAL = ART / 'vision_advance_20261120/eval'
sys.path.insert(0, str(ART / 'vision_advance_20261120/audit'))
from behavior import action, fired, option, public_threats, read_game
sys.path.insert(0, str(ART / 'vision_command_20261120/eval'))
import casualties as tracker

tracker.home = lambda split, arm, i: ORIGINAL / 'games' / split / arm / f'{i:03}'
SPLITS = {'D1':64, 'D2':64, 'R':128}
ARM = 'split_muster'


def health(unit):
    return sum(unit[2:4])


def frame(row, following):
    allies, enemies = row['allies'], row['visible_enemies']
    incoming = {a:sorted(public_threats(row, a)) for a in allies}
    enemy_sources = set().union(*incoming.values())
    exposed = {a for a, targets in incoming.items() if targets}
    support = {e:[a for a in allies if option(row, a, e)] for e in enemies}
    ready = {e:[a for a in actors if allies[a][4]<=8] for e, actors in support.items()}
    shots = {a:'e' + str(action(row, a)-6) for a in allies
             if action(row, a)>=6 and row['native'][int(a[1:])]=='accepted' and fired(row, following, a)}
    stressed = 1 <= len(enemy_sources) <= 2
    isolated = {e for e in enemy_sources if stressed and len(support[e]) >= 2 and len(support[e]) > len(enemy_sources)}
    shared_alternative = [e for e, actors in support.items() if len(shots)>=2 and shots.keys() <= set(actors)]
    return dict(step=row['step'], sources=sorted(enemy_sources), exposed=sorted(exposed),
                incoming=incoming, visible=sorted(enemies), support=support, ready=ready, shots=shots,
                isolated=sorted(isolated), common_for_shooters=shared_alternative)


def first_three(frames, require_visibility=False, cap_exposed=False):
    for i in range(2, len(frames)):
        window = frames[i-2:i+1]
        if require_visibility and any(len(f['visible'])!=5 for f in window):
            continue
        if cap_exposed and any(len(f['exposed']) > 2 for f in window):
            continue
        matched = sorted(set.intersection(*(set(f['isolated']) for f in window)))
        if matched:
            return i-2, matched
    return None


def run_game(split, index):
    ep, rows = read_game(split, ARM, index)
    deaths = tracker.deaths(split, ARM, index)
    tallies = Counter(d['side'] for d in deaths)
    assert (tallies['friendly'], tallies['enemy']) == (ep['info']['dead_allies'], ep['info']['dead_enemies'])
    first_dead = min(deaths, key=lambda d:d['loop'])
    observations = [frame(r, rows[j+1]) for j,r in enumerate(rows[:-1]) if r['step'] < first_dead['step']]
    precontact = next((f for f in observations if f['sources']), None)
    marker = {'first_visible_threat':precontact}
    marker['first_1_2_exposed'] = next((f for f in observations if 1<=len(f['exposed'])<=2), None)
    marker['first_1_2_sources'] = next((f for f in observations if 1<=len(f['sources'])<=2), None)
    marker['first_3plus_sources_1_2_exposed'] = next((f for f in observations if len(f['sources'])>=3 and 1<=len(f['exposed'])<=2), None)
    marker['first_local_superiority'] = next((f for f in observations if f['isolated']), None)
    marker['first_common_target_volley'] = next((f for f in observations if f['common_for_shooters']), None)
    windows = {}
    for key, all_visible, cap_exposed in [('three',False,False),('three_all_visible',True,False),
                                          ('three_few_own_exposed',False,True),
                                          ('three_few_own_exposed_all_visible',True,True)]:
        candidate = first_three(observations, all_visible, cap_exposed)
        if candidate is None:
            continue
        i, same = candidate
        span = observations[i:i+3]
        start = span[0]['step'] - 1
        initial, final = rows[start], rows[start+3]
        # The end observation is still before the first death, so five friendly units remain.
        own_lost = sum(health(u) for u in initial['allies'].values()) - sum(health(u) for u in final['allies'].values())
        windows[key] = dict(
            window=span, targets=same, own_net_hp_shield_lost=round(own_lost,2),
            targets_net_hp_shield_lost={e:round(health(initial['visible_enemies'][e])-health(final['visible_enemies'][e]),2)
                                       if e in final['visible_enemies'] else None for e in same},
            shooters_on_target={e:sorted({a for f in span for a,t in f['shots'].items() if t==e}) for e in same})
    loss = ep['info']['dead_allies']
    return dict(split=split, scene=index, seed=ep['sc2_seed'], layout_controller=rows[0]['tactic']['controller'],
                outcome=ep['outcome'], friendly_deaths=loss, enemy_deaths=ep['info']['dead_enemies'],
                first_death=first_dead, first_loop_deaths=[d for d in deaths if d['loop']==first_dead['loop']],
                markers=marker, persistent=windows)


def tally(records):
    selected = list(records)
    return dict(games=len(selected), wins=sum(r['outcome']=='win' for r in selected),
                losses=sum(r['outcome']=='loss' for r in selected),
                no_friendly_death_wins=sum(r['outcome']=='win' and r['friendly_deaths']==0 for r in selected))


def summarize(records):
    stats = {'all':tally(records)}
    for k in records[0]['markers']:
        stats[k] = tally(r for r in records if r['markers'][k] is not None)
    for k in ['three','three_all_visible','three_few_own_exposed','three_few_own_exposed_all_visible']:
        stats[k] = tally(r for r in records if k in r['persistent'])
        stats[k+'_physical_and_fired'] = tally(r for r in records if k in r['persistent'] and
                                                any(len(a)>=2 for a in r['persistent'][k]['shooters_on_target'].values()))
    for kind,low,high in [('sources',1,2),('sources',3,5),('exposed',1,2),('exposed',3,5)]:
        stats[f'first_contact_{kind}_{low}_{high}'] = tally(r for r in records if r['markers']['first_visible_threat']
                                                               and low<=len(r['markers']['first_visible_threat'][kind])<=high)
    for united in [True,False]:
        stats['first_volley_' + ('single_target' if united else 'multiple_targets')] = tally(
            r for r in records if (f := r['markers']['first_common_target_volley']) and (len(set(f['shots'].values()))==1)==united)
    return stats


def main():
    records = [run_game(s,i) for s, n in SPLITS.items() for i in range(1,n+1)]
    assert len({r['seed'] for r in records})==len(records)==256
    counts = summarize(records)
    tables = {g:summarize([r for r in records if r['layout_controller']==g]) for g in ('kite','muster_contact')}
    assert counts['all']['wins']==195 and counts['all']['losses']==61
    for p,data in [('summary.json',dict(totals=counts,by_branch=tables,predeath='step strictly before the decision interval containing the first permanent native SC2 death',
        reach='Visible attacker center distance <= native ground weapon range + both unit radii. Incoming is geometric potential, enemy cooldown and hidden units unavailable. Friendly edges also require legal attack mask. Rounding to 0.001 can affect exact boundary.',
        isolation='1 or 2 distinct visible enemies can cover anyone; for one such enemy, strictly more allied units can geometrically and legally attack it than there are visible threat sources, and at least two can attack it. Three requires same target for three successive pre-death decision starts. Target may already be on cooldown. All-visible variant requires all 5 enemies visible on each of the 3 starts.',
        focus='First pre-death decision with accepted attacks and confirmed own cooldown reset in at least two actors, all having at least one common physical and legal alternative at step start. Actual chosen orders may be on one or more targets. Resets cannot uniquely attribute damage or verify the specific victim. First events are evaluated once per game; post-hoc observational cohorts.',
        runner_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest())),('games.json',records)]:
        (HERE / p).write_text(json.dumps(data,separators=(',',':'))+'\n')
    print(json.dumps(counts,indent=2))


if __name__=='__main__':
    main()
