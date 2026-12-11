"""Work order #L-10, phase 0: the 600-opening development manifest the capability card needs, the two decomposition
schedules, and the frozen K0 gap summary.

  l10_prepare.py dev-manifest   z_dev 300 + z_dev2 300 -> tz90_20261129/manifests/z_dev12.json (600 openings)
  l10_prepare.py schedules      -> rl_v4/runs/l10_bane_loop/schedules/p0_cond_nofm_in_window.json (the work order's)
                                   and p0_cond_fm_in_window.json (extra: isolates the in-window FM effect)
  l10_prepare.py gap            -> rl_v4/runs/l10_bane_loop/gap_summary.json + gap_summary.sha256 + gap_freeze.json

Why a merged development manifest: G-9's capability card requires one manifest hash per training seed inside an arm
(option_analysis.load_evaluations), so z_dev and z_dev2 cannot be pooled as two manifests. z_dev12 holds the same 600
episode_configs under their original sc2_seeds (z_dev first, then z_dev2), re-indexed 0..599 with a recomputed top-level
sha256, exactly like the baneling training manifests.

Why a second schedule: under `legacy_parity` K0 always applies the forward model and keeps the anti-Baneling branch
switched on for all units; a `conditional` schedule switches that branch off outside option windows and gates the
forward model by `apply_fm_during_option`. The work order's schedule therefore measures "FM off in window" and "no
evasion outside windows" together; the extra schedule (conditional with FM on in window) separates the two.

The gap summary is built ONLY from the frozen K0 audit of work order L-9 (tz90_20261129/l9_zerg_bane_gap_audit.json):
objective statistics of the incumbent expert, no K1 information, no action prescription.
"""
import hashlib
import json
import sys
import time
from pathlib import Path

TZ = Path('/home/ubuntu/yunpan/RSI-STAR/artifacts/tz90_20261129')
RS = TZ.parents[1]
S = RS / 'artifacts/protoss95_glm_20261125'
OUT = S / 'rl_v4/runs/l10_bane_loop'
canonical = lambda o: json.dumps(o, sort_keys=True, separators=(',', ':'))   # noqa: E731
sha = lambda data: hashlib.sha256(data).hexdigest()   # noqa: E731


def top_sha256(manifest):
    return sha(canonical({k: v for k, v in manifest.items() if k != 'sha256'}).encode())


def write_once(path, text):
    """A frozen artefact is never silently replaced: write it, or check that what is there is byte-identical."""
    data = path.read_bytes() if path.is_file() else None
    if data is not None and data != text.encode():
        raise SystemExit('%s already exists with other content: not overwritten' % path)
    if data is None:
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(text)
    return sha(text.encode())


def dev_manifest():
    parts = [json.loads((TZ / 'manifests' / (name + '.json')).read_text()) for name in ('z_dev', 'z_dev2')]
    if parts[0]['env_args'] != parts[1]['env_args'] or parts[0]['version'] != parts[1]['version']:
        raise SystemExit('z_dev and z_dev2 do not share version / env_args')
    episodes = []
    for part in parts:
        for ep in part['episodes']:
            episodes.append(dict(index=len(episodes), sc2_seed=ep['sc2_seed'], episode_config=ep['episode_config'], sha256=ep['sha256']))
    manifest = dict(version=parts[0]['version'], seed=parts[0]['seed'], env_args=parts[0]['env_args'], episodes=episodes)
    manifest['sha256'] = top_sha256(manifest)
    digest = write_once(TZ / 'manifests/z_dev12.json', json.dumps(manifest, sort_keys=True, separators=(',', ':')) + '\n')
    back = json.loads((TZ / 'manifests/z_dev12.json').read_text())
    problems = [] if back == manifest and top_sha256(back) == back['sha256'] else ['z_dev12 does not read back']
    origins = {ep['sc2_seed']: name for name, part in zip(('z_dev', 'z_dev2'), parts) for ep in part['episodes']}
    if len(origins) != 600 or any(origins.get(ep['sc2_seed']) is None for ep in episodes):
        problems.append('a seed of z_dev12 is in neither z_dev nor z_dev2')
    info = dict(path=str(TZ / 'manifests/z_dev12.json'), episodes=len(episodes), sha256=manifest['sha256'], file_sha256=digest,
                baneling_openings=sum('baneling' in ep['episode_config']['team_gen']['ally_team'] for ep in episodes),
                sources={name: sha((TZ / 'manifests' / (name + '.json')).read_bytes()) for name in ('z_dev', 'z_dev2')},
                layout='positions 0..299 are z_dev (sc2_seed 314000000 + i), 300..599 are z_dev2 (314100000 + i - 300)', problems=problems)
    (OUT / 'dev_manifest_provenance.json').write_text(json.dumps(info, indent=1) + '\n')
    print(json.dumps(info))
    return 0 if not problems else 1


def schedules():
    p0 = json.loads((S / 'rl_v4/schedules/p0_legacy_zerg.json').read_text())
    made = {}
    for name, fm, description in (
            ('p0_cond_nofm_in_window', False, 'K0 reference for the K1 comparison: P0 trigger and exit, conditional mode, forward model off inside the option window'),
            ('p0_cond_fm_in_window', True, 'Extra decomposition arm: as p0_cond_nofm_in_window but with the forward model on inside the option window')):
        schedule = json.loads(json.dumps(p0))
        schedule.update(name=name.upper(), description=description, mode='conditional')
        schedule['post_handover']['apply_fm_during_option'] = fm
        path = OUT / 'schedules' / (name + '.json')
        digest = write_once(path, json.dumps(schedule, indent=2, sort_keys=True) + '\n')
        made[name] = dict(path=str(path), file_sha256=digest, apply_fm_during_option=fm,
                          entry_equals_p0=schedule['entry'] == p0['entry'], termination_equals_p0=schedule['termination'] == p0['termination'],
                          scope_equals_p0=schedule['scope'] == p0['scope'])
    sys.path.insert(0, str(RS))
    from rl_v4.zerg_option_shell import validate_schedule
    for name, info in made.items():
        validate_schedule(json.loads(Path(info['path']).read_text()))          # raises on anything G-9 would refuse
    (OUT / 'schedules/provenance.json').write_text(json.dumps(made, indent=1) + '\n')
    print(json.dumps(made))
    return 0


def gap():
    audit_path = TZ / 'l9_zerg_bane_gap_audit.json'
    audit_bytes = audit_path.read_bytes()
    s = json.loads(audit_bytes)['summary']
    tags = ('有点杀机会的爆虫近身引爆', '10 拍内首次减员', '窗口附近被炸死 ≥1', '单拍被炸死 ≥2', '就绪刺蛇反复撤退', '无明显爆虫相关特征')
    loss_tags = {tag: sum(n for kinds, n in s['loss_kinds'].items() if tag in kinds) for tag in tags}
    ev, sp, rt, op = s['evade'], s['splash'], s['retreat'], s['opportunity']
    strat = {}
    for title, rows in s['entry'].items():
        if isinstance(rows, list) and any(isinstance(r, dict) and 'key' in r for r in rows):   # stratification tables only (the audit keeps its first-vs-last Fisher p as a trailing row without a bucket)
            p_value = next((r['fisher_p_first_last'] for r in rows if isinstance(r, dict) and 'key' not in r and 'fisher_p_first_last' in r), None)
            strat[title] = [dict(bucket=r['key'], games=r['games'], wins=r['wins'], rate=round(r['rate'], 4), wilson95=[round(x, 4) for x in r['ci']],
                                 **({'fisher_p_first_last': round(p_value, 4)} if p_value is not None else {})) for r in rows if isinstance(r, dict) and 'key' in r]
    gap = dict(
        schema='l10-gap-summary-v1',
        evidence_role='K0 development audit only; frozen before any S_bane (K1) result existed',
        incumbent=dict(arm='BEST_Z_EXPERT', spec='z_v1:base=clean,fm=on,fm_len=48,fm_moves=1,fm_thr=10.0', schedule='P0_LEGACY_ZERG', target_slot='bane_response'),
        panel=dict(development='z_dev 300 + z_dev2 300', games=s['games'], wins=s['wins'], baneling_games=s['bane_games'], baneling_wins=s['bane_wins'],
                   baneling_losses=s['bane_losses'], no_baneling_games=s['games'] - s['bane_games'], no_baneling_wins=s['wins'] - s['bane_wins']),
        source=dict(audit='tz90_20261129/l9_zerg_bane_gap_audit.json', audit_sha256=sha(audit_bytes), collected_in='work order #L-9 phase A',
                    aligned_with_history='401/600 game by game', note='233 baneling games are the expert playing its own roster that contains a Baneling'),
        k0_observations=dict(
            evade_trigger=dict(games_triggered='all %d/%d' % (ev['all']['trig'], s['bane_games']), wins='%d/%d' % (ev['win']['trig'], s['bane_wins']),
                               losses='%d/%d' % (ev['loss']['trig'], s['bane_losses']),
                               windows_per_triggered_game=dict(wins=round(ev['win']['per_game'], 2), losses=round(ev['loss']['per_game'], 2), all=round(ev['all']['per_game'], 2)),
                               window_beats=dict(mean=round(ev['all']['mean_len'], 2), median=ev['all']['med_len'], p90=ev['all']['p90_len']),
                               evade_share_of_combat_beats_pooled=dict(wins=round(ev['win']['pooled'], 4), losses=round(ev['loss']['pooled'], 4), all=round(ev['all']['pooled'], 4)),
                               unit_beats_in_branch=dict(wins=ev['win']['units'], losses=ev['loss']['units'], retreat_moves=dict(wins=ev['win']['moves'], losses=ev['loss']['moves']),
                                                         kill_shots=dict(wins=ev['win']['kills'], losses=ev['loss']['kills']))),
            multi_ally_hit_near_window=dict(definition='a beat with >= 2 living allies each losing >= 15% HP, inside a window or within 2 beats after it',
                                            wins='%d/%d' % (sp['胜局']['games_near'], sp['胜局']['games']), losses='%d/%d' % (sp['负局']['games_near'], sp['负局']['games']),
                                            fisher_p_wins_vs_losses=0.0088,
                                            compact_has_baneling='%d/%d' % (sp['集中·有爆虫']['games_near'], sp['集中·有爆虫']['games']),
                                            spread_has_baneling='%d/%d' % (sp['分散·有爆虫']['games_near'], sp['分散·有爆虫']['games']),
                                            games_with_a_death_in_event=dict(wins=sp['胜局']['games_near_dead'], losses=sp['负局']['games_near_dead'])),
            retreat_cost=dict(retreated_hydra_beats=rt['合计']['hydra_evade_moves'], cooldown_le_4=rt['合计']['ready_retreated'],
                              share_cooldown_le_4=round(rt['合计']['ready_retreated'] / rt['合计']['hydra_evade_moves'], 4), cooldown_eq_0=rt['合计']['zero_retreated'],
                              all_had_a_target=rt['合计']['ready_target_retreated'] == rt['合计']['ready_retreated']),
            killable_enemy_bane=dict(definition='enemy Baneling with hp <= 24 and >= 2 friendly Hydralisks nearby', banes_with_opportunity=op['合计']['banes_with_opportunity'],
                                     opportunity_beats=op['合计']['opportunities'], beats_without_any_attacker=op['合计']['opportunity_untargeted'],
                                     outcome=dict(exploded_near_team=op['合计']['opp_exploded_near'], removed_without_damage=op['合计']['opp_removed_clean'], alive_or_unseen=op['合计']['still']),
                                     certainty_of_those_explosions=s['bane_end_certain']),
            loss_tags=dict(definition='85 lost baneling games; a game can carry several tags', **loss_tags),
            entry_stratification=strat,
            entanglement_note='The ready-Hydra count at entry is entangled with how many Hydralisks are alive at entry: 35 of the 45 games with 0 ready Hydralisks had at most one Hydra alive. '
                              'Rosters with at most one Hydralisk win 68/86 against 80/147 with two or more (Fisher p = 0.0001); in the 367 games without a Baneling the direction reverses (34/53 against 219/314).',
            scope_note='Observations of the incumbent expert on 233 games, not interventions; first-vs-last Fisher tests per stratification, no multiple-comparison correction.'),
        explicitly_excluded=['any K1 / S_bane result', 'any action prescription or skill suggestion', 'any validation or sealed panel'])
    path = OUT / 'gap_summary.json'
    digest = write_once(path, json.dumps(gap, indent=1, ensure_ascii=False, sort_keys=True) + '\n')
    write_once(OUT / 'gap_summary.sha256', '%s  gap_summary.json\n' % digest)
    freeze = dict(file=str(path), sha256=digest, frozen_at=time.strftime('%F %T'), source_audit_sha256=sha(audit_bytes),
                  k1_results_existed_at_freeze=sorted(p.name for p in OUT.glob('s_bane_*')) + (['s_bane_init'] if (OUT / 's_bane_init').exists() else []))
    (OUT / 'gap_freeze.json').write_text(json.dumps(freeze, indent=1) + '\n')
    print(json.dumps(dict(sha256=digest, loss_tags=loss_tags, strat_tables=sorted(strat), freeze=freeze), ensure_ascii=False))
    return 0


if __name__ == '__main__':
    commands = dict(**{'dev-manifest': dev_manifest, 'schedules': schedules, 'gap': gap})
    if len(sys.argv) != 2 or sys.argv[1] not in commands:
        raise SystemExit(__doc__)
    sys.exit(commands[sys.argv[1]]())
