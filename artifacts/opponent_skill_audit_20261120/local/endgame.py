"""Describe 1v1 endings using archived native death events, public traces and enemy replay observations."""
from collections import Counter
from itertools import groupby
import gzip
import json
from pathlib import Path
from math import dist

from inspect_windows import ARM, HERE, read_game, tracker, fired


NAMES = {4:'Colossus',73:'Zealot',74:'Stalker'}


def duel_snapshots(roster, deaths):
    remaining = {side:roster.copy() for side in ('friendly','enemy')}
    duel, loop_at_duel = None, None
    for loop, group in groupby(deaths, key=lambda d:d['loop']):
        for d in group:
            remaining[d['side']][d['type']] -= 1
            assert min(remaining[d['side']].values()) >= 0
        if not duel and all(sum(counts.values())==1 for counts in remaining.values()):
            duel = {side:next(remaining[side].elements()) for side in remaining}
            loop_at_duel = loop
    return duel,loop_at_duel,{side:list(ct.elements()) for side,ct in remaining.items()}


def shot_order(ours, theirs, last_fully_measured_step):
    # Ally reset is measured in eight-loop bins and needs a surviving next observation.
    candidates = [n for n in (ours, theirs) if n is not None]
    if not candidates or min(candidates)>last_fully_measured_step:
        return 'unresolved'
    if ours == theirs:
        return 'same_8_loop_window'
    if theirs is None or (ours is not None and ours < theirs):
        return 'friendly_first'
    return 'enemy_first'


def collect():
    cases, last_foes = [], Counter()
    terminal = Counter()
    for p in sorted((HERE.parent/'opponent/games').glob('*.json.gz')):
        replay = json.load(gzip.open(p, 'rt'))
        split, index = replay['split'], replay['index']
        ep, rows = read_game(split, ARM, index)
        assert ep['sc2_seed']==replay['seed'] and ep['replay_sha256']==replay['replay_sha256'] and len(rows)==len(replay['frames'])
        events = sorted(tracker.deaths(split, ARM, index),key=lambda d:d['loop'])
        roster = Counter(NAMES[u[0]] for u in rows[0]['allies'].values())
        duel, onset, last = duel_snapshots(roster, events)
        win = ep['outcome']=='win'
        assert len(last['enemy'])==5-ep['info']['dead_enemies']
        if not win and len(last['enemy'])==1:
            last_foes[last['enemy'][0]] += 1
        terminal[ep['outcome']] += 1
        frames = replay['frames']
        observed = [i for i,f in enumerate(frames) if f['alive']==[1,1]]
        if not duel:
            assert not observed
            continue
        rec = dict(seed=replay['seed'],split=split,scene=index,outcome=ep['outcome'],duel_start_loop=onset,
                   friendly=duel['friendly'],enemy=duel['enemy'],terminal_enemy=last['enemy'],
                   one_vs_one_at_decision=bool(observed))
        cases.append(rec)
        if not observed:
            continue
        init = observed[0]
        row = rows[init]
        unit_id, unit = next(iter(row['allies'].items()))
        assert NAMES[unit[0]]==duel['friendly'] and frames[init]['loop']>=onset
        enemy = next(iter(row['visible_enemies'].values()),None)
        assert len(row['visible_enemies'])<=1
        if enemy:
            assert NAMES[enemy[0]]==duel['enemy']
        own = None; enemy_shot = None; last_measured=0
        for i in observed:
            f, r = frames[i], rows[i]
            if enemy_shot is None and f['fired']:
                enemy_shot = f['step']
            if i+1<len(rows) and unit_id in rows[i+1]['allies']:
                last_measured = r['step']
                if own is None and fired(r,rows[i+1],unit_id):
                    own = r['step']
        rec.update(first_decision=row['step'], first_decision_loop=frames[init]['loop'],
                   friendly_hp_shield=unit[2:4], enemy_hp_shield=enemy[2:4] if enemy else None,
                   separation=round(dist(unit[1],enemy[1]),3) if enemy else None,
                   own_first_cd_reset_step=own,enemy_first_cd_reset_step=enemy_shot,
                   last_fully_compared_step=last_measured,
                   first_shot_after_first_duel_decision=shot_order(own,enemy_shot,last_measured))
        match = next((rows[i] for i in observed if rows[i]['visible_enemies']), None)
        if match:
            friend = next(iter(match['allies'].values())); foe=next(iter(match['visible_enemies'].values()))
            rec['first_mutual_state'] = dict(step=match['step'], own_hp_shield=friend[2:4],enemy_hp_shield=foe[2:4],
                                          separation=round(dist(friend[1],foe[1]),3))
    assert dict(terminal)=={'win':195,'loss':61}
    return cases,last_foes


def outcomes(cases):
    return dict(Counter(r['outcome'] for r in cases))


def report():
    cases, last_foes = collect()
    grid = [r for r in cases if r['one_vs_one_at_decision']]
    assert len(grid)==74
    shots = [r for r in grid if r['own_first_cd_reset_step'] is not None or r['enemy_first_cd_reset_step'] is not None]
    equal = [r for r in grid if r['friendly']==r['enemy'] and r['friendly_hp_shield']==r['enemy_hp_shield']]
    visible_equal = [r for r in grid if r['friendly']==r['enemy'] and (f:=r.get('first_mutual_state'))
                     and f['own_hp_shield']==f['enemy_hp_shield']
                     and all(t is None or t>=f['step'] for t in (r['own_first_cd_reset_step'],r['enemy_first_cd_reset_step']))]
    out = dict(scenes=256, exact_duel_after_grouping_same_loop_deaths=outcomes(cases),
        one_on_one_at_decision=outcomes(grid), observed_at_least_one_weapon_fired=outcomes(shots),
        visible_hp_at_first_duel_decision=outcomes(r for r in grid if r['enemy_hp_shield'] is not None),
        by_friendly_enemy={f'{a}-{e}':outcomes(r for r in grid if r['friendly']==a and r['enemy']==e)
                           for a,e in sorted({(r['friendly'],r['enemy']) for r in grid})},
        same_type_equal_hp_and_shield_at_first_duel_decision=outcomes(equal),
        equal_cases=[{k:r[k] for k in ('seed','outcome','friendly','first_decision','own_first_cd_reset_step','enemy_first_cd_reset_step','first_shot_after_first_duel_decision')} for r in equal],
        same_type_equal_on_first_visible_duel_grid_no_earlier_observed_shot=outcomes(visible_equal),
        early_visible_equal_cases=[{k:r[k] for k in ('seed','outcome','friendly','first_mutual_state','own_first_cd_reset_step','enemy_first_cd_reset_step','first_shot_after_first_duel_decision')} for r in visible_equal],
        single_enemy_survivor_after_loss=dict(last_foes),
        all_grid_by_first_detectable_shot={key:outcomes(r for r in grid if r['first_shot_after_first_duel_decision']==key)
                                          for key in ('friendly_first','same_8_loop_window','enemy_first','unresolved')},
        definitions='Exact 1v1 counts permanent tracker deaths in native-loop groups. A decision-grid 1v1 is confirmed by offline observer before a decision. Compared shot order begins at the first decision grid where both have one living unit. Own fire uses cooldown reset across 8 loops with a surviving subsequent observation. Enemy fire uses raw native-loop cooldown reset; grouped to same decision scale, simultaneous order within a bin is unresolved. Starting HP and shield must each match individually and be observed; missing public enemy HP stays unknown. First-visible supplement excludes earlier observed shooting. Other causes such as splash or projectiles already in flight are not excluded.',
        cases=cases)
    (HERE/'endgame.json').write_text(json.dumps(out,separators=(',',':'))+'\n')
    print(json.dumps({k:v for k,v in out.items() if k not in ('cases','definitions')},indent=2))


if __name__=='__main__':
    report()
