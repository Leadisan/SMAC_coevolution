"""Audit complete native SMACv2 episodes against the preregistered metric contract."""
import argparse
from collections import Counter
from functools import lru_cache
import hashlib
from itertools import combinations
import json
import math
from pathlib import Path
import random
import sys

HERE = Path(__file__).resolve().parent
STUDY = HERE.parent
ROOT = STUDY.parents[1]
sys.path.insert(0, str(ROOT / 'SMAC_skills' / 'skills'))
sys.dont_write_bytecode = True
from current.skills.movement_scoring import predicted_move

CONTRACT_SHA = '2cd92d8155ee0e0a112773280da8dc9080deeb4dbb3b99f50ff18d825a7908c3'
FOCUS = {'adaptive_focus_fire', 'focus_fire_budget'}
METRICS = (
    'has_legal_move', 'has_lower_exposure_move', 'submitted_move',
    'accepted_lower_exposure_move', 'observed_position_changed', 'survived_risk',
    'survived_and_lower_exposure', 'accepted_lower_move_and_survived_lower_exposure', 'accepted_lower_move_protection_and_bound_handoff', 'handoff_eligible', 'handoff_realized',
    'any_target_handoff_eligible', 'any_target_handoff_realized',
)


def read(path):
    return json.loads(path.read_text())


def digest(path):
    h = hashlib.sha256()
    with path.open('rb') as f:
        for block in iter(lambda: f.read(1024 * 1024), b''):
            h.update(block)
    return h.hexdigest()


def canonical(obj):
    return json.dumps(obj, sort_keys=True, separators=(',', ':'), allow_nan=False).encode()


def save(name, obj):
    dest = HERE / name
    tmp = dest.with_suffix('.tmp')
    tmp.write_text(json.dumps(obj, indent=2, ensure_ascii=False, allow_nan=False) + '\n')
    tmp.replace(dest)


def index(actor):
    return int(actor[1:])


def hp(unit):
    return (unit['health'] + unit['shield']) / (unit['max_health'] + unit['max_shield'])


def requested(skill):
    if not skill['coevolution']['decision_boundary']:
        return False
    mechanism = skill.get('mechanism', {})
    return mechanism.get('requested_choice', skill['coevolution']['choice']) == 'cover_retreat'


def executed(skill):
    return skill['coevolution']['decision_boundary'] and skill['skill'] == 'cover_retreat'


def count_exposure(state, actor):
    rows = state['relations'].get(actor, {})
    flags = [rows.get(e, {}).get('in_enemy_weapon_range') for e in state['visible_enemies']]
    return None if None in flags else sum(flags)


def projected_count(state, actor, position):
    """Known attack range plus unit radii for each current compatible visible enemy."""
    unit = state['allies'][actor]
    types = {'any', 'air' if unit['is_flying'] else 'ground'}
    if unit['unit_type_id'] == 4:
        types.add('air')
    count = 0
    for ident, enemy in state['visible_enemies'].items():
        status = state['relations'].get(actor, {}).get(ident, {}).get('enemy_weapon_range_status')
        if status == 'no_compatible_weapon':
            continue
        profile = state['unit_type_profiles'].get(str(enemy['unit_type_id']), {})
        weapons = [w for w in profile.get('weapons', []) if w.get('target_type') in types]
        if status not in ('in_range', 'out_of_range') or not profile.get('known') or not weapons or any(w.get('range') is None for w in weapons):
            return None
        reach = max(w['range'] for w in weapons) + unit['radius'] + enemy['radius']
        count += math.dist(position, enemy['position']) <= reach
    return count


def opportunities(payload, actor):
    state = payload['state']
    legal = sorted(int(a) for a in payload['questions'][actor]['criteria'] if 2 <= int(a) <= 5)
    unit = state['allies'][actor]
    profile = state['unit_type_profiles'].get(str(unit['unit_type_id']), {})
    stand = count_exposure(state, actor)
    projections = {}
    for action in legal:
        if profile.get('movement_speed_native') is None or str(action) not in state['movement_candidates'].get(actor, {}):
            projections[action] = None
        else:
            dest = predicted_move(state, actor, action)['destination']
            projections[action] = projected_count(state, actor, dest)
    lower = [a for a, n in projections.items() if n is not None and stand is not None and n < stand]
    has_lower = bool(lower) if lower or not legal or (stand is not None and None not in projections.values()) else None
    return legal, stand, projections, lower, has_lower


def attacks(row):
    legal, accepted = {}, {}
    state = row['obs']['state']
    for actor, q in row['obs']['questions'].items():
        if not state['allies'][actor]['alive']:
            continue
        targets = [f'e{int(a)-6}' for a in q['criteria'] if int(a) >= 6]
        assert set(targets) <= set(state['visible_enemies'])
        for target in targets:
            legal.setdefault(target, []).append(actor)
        native = row['native']
        action = native['actions'][index(actor)]
        assert str(action) in q['criteria']
        feedback = native['feedback']['actors'][actor]
        assert int(feedback['requested_action_id']) == action
        if action >= 6 and feedback['submission'] == 'accepted':
            target = f'e{action-6}'
            assert str(feedback['command']['target_tag']) == str(state['visible_enemies'][target]['tag'])
            assert feedback['command']['target_unit'] in (target, None) and feedback['command']['kind'] == 'attack'
            accepted.setdefault(target, []).append(actor)
    return legal, accepted


def support_counts(rows, supporters, target):
    counts = Counter({k: 0 for k in ['alive_actor_steps','legal_attack_actor_steps','accepted_attack_actor_steps',
                                      'legal_bound_target_actor_steps','accepted_bound_target_actor_steps']})
    for row in rows:
        legal, accepted = row['attacks']
        alive = set(a for a in supporters if row['obs']['state']['allies'][a]['alive'])
        counts['alive_actor_steps'] += len(alive)
        counts['legal_attack_actor_steps'] += len(alive.intersection(a for acts in legal.values() for a in acts))
        counts['accepted_attack_actor_steps'] += len(alive.intersection(a for acts in accepted.values() for a in acts))
        counts['legal_bound_target_actor_steps'] += len(alive.intersection(legal.get(target, [])))
        counts['accepted_bound_target_actor_steps'] += len(alive.intersection(accepted.get(target, [])))
    return dict(counts)


def handoff(rows, stop, target):
    steps = []
    for i in range(stop, min(len(rows), stop + 2)):
        row = rows[i]
        legal, accepted = row['attacks']
        steps.append(dict(decision=i, skill=row['skill']['skill'], target_visible=target in row['obs']['state']['visible_enemies'],
                          common_legal={t: a for t, a in legal.items() if len(a) >= 2},
                          common_accepted={t: a for t, a in accepted.items() if len(a) >= 2}))
    def check(metric, bound, require_focus):
        return any((target in step[metric] if bound else bool(step[metric]))
                   and (not require_focus or step['skill'] in FOCUS) for step in steps)
    return dict(decisions=steps, observed_steps=len(steps), early_terminal=len(steps) < 2,
                bound_target_observed=any(s['target_visible'] for s in steps),
                explicit_focus_budget_selected=any(s['skill'] == 'focus_fire_budget' for s in steps),
                eligible=check('common_legal', True, False), realized=check('common_accepted', True, True),
                any_target_eligible=check('common_legal', False, False), any_target_realized=check('common_accepted', False, True))


def anchor(rows, start, meta):
    row = rows[start]
    payload, skill = row['obs'], row['skill']
    state = payload['state']
    living = [a for a, u in state['allies'].items() if u['alive']]
    actor = min(living, key=lambda a: (hp(state['allies'][a]), index(a)))
    supporters = sorted(set(living) - {actor}, key=index)
    origin = state['allies'][actor]['position']
    target = min(state['visible_enemies'], key=lambda e: (math.dist(origin, state['visible_enemies'][e]['position']), index(e)), default=None)
    legal, stand, projections, lower, has_lower = opportunities(payload, actor)
    native = row['native']
    action = native['actions'][index(actor)]
    feedback = native['feedback']['actors'][actor]
    stop = next((i for i in range(start+1, len(rows)) if rows[i]['skill']['coevolution']['decision_boundary']), len(rows))
    trace = []
    for i in range(start, min(len(rows), start + 5)):
        after = rows[i]['obs']['state']
        unit = after['allies'][actor]
        trace.append(dict(decision=i, alive=unit['alive'], hp_ratio=hp(unit),
                          exposure=count_exposure(after, actor) if unit['alive'] else None,
                          visible_enemies=sorted(after['visible_enemies']), position=unit['position']))
    all_dead_at_early_terminal = start+4 >= len(rows) and meta['info'].get('dead_allies') == len(state['allies'])
    dead = any(not t['alive'] for t in trace) or all_dead_at_early_terminal
    have_end = len(trace) == 5
    survived = False if dead else (True if have_end else None)
    same_roster = trace[0]['visible_enemies'] == trace[-1]['visible_enemies'] if have_end else None
    raw_lower = None
    if survived and trace[-1]['exposure'] is not None and stand is not None:
        raw_lower = trace[-1]['exposure'] < stand
    protected = False if dead else (raw_lower if same_roster else None)
    moved = math.dist(origin, trace[1]['position']) > 0 if len(trace) > 1 and trace[1]['alive'] else None
    accepted_lower = (None if action in legal and (projections[action] is None or stand is None)
                      and feedback['submission']=='accepted' else action in lower and feedback['submission']=='accepted')
    def all_observed(*values):
        return False if False in values else (None if None in values else True)
    protection_chain = all_observed(accepted_lower, protected)
    is_exec = executed(skill)
    successor = handoff(rows, stop, target) if is_exec else None
    return dict(decision=start, game_loop=skill['game_loop'], prefix_and_current_observation_sha256=row['pre_digest'],
                executed_cover=is_exec, bound_protected=actor, bound_target=target, bound_supporters=supporters,
                actual_retreat_roles=skill.get('retreat_units', []), actual_support_roles=skill.get('cover_units', []),
                actual_cover_assignments=skill.get('cover_assignments', {}), mechanism=skill.get('mechanism'),
                initial_hp_ratio=hp(state['allies'][actor]), has_legal_move=bool(legal), legal_move_ids=legal,
                standing_exposure=stand, projected_exposure_by_move=projections, lower_exposure_move_ids=lower,
                has_lower_exposure_move=has_lower, executor_move=skill.get('retreat_actions', {}).get(actor),
                native_action=action, native_submission=feedback['submission'], submitted_move=action in legal,
                accepted_lower_exposure_move=accepted_lower,
                accepted_lower_move_and_survived_lower_exposure=protection_chain,
                accepted_lower_move_protection_and_bound_handoff=all_observed(protection_chain, successor['realized']) if successor else None,
                observed_position_changed=moved, risk_trace=trace, survived_risk=survived, all_dead_at_early_terminal=all_dead_at_early_terminal,
                risk_endpoint_available=have_end, risk_visible_roster_equal=same_roster, survivor_raw_exposure_lower=raw_lower,
                survived_and_lower_exposure=protected,
                support_entry=support_counts([row], supporters, target), support_invocation=support_counts(rows[start:stop], supporters, target),
                assigned_skill=skill['skill'], duration_to_next_decision_or_terminal=stop-start,
                ended_by=rows[stop-1].get('end') or ('battle_terminal' if stop == len(rows) else 'boundary_without_logged_reason'),
                terminal_before_next_boundary=stop==len(rows), handoff=successor,
                handoff_eligible=successor['eligible'] if successor else None, handoff_realized=successor['realized'] if successor else None,
                any_target_handoff_eligible=successor['any_target_eligible'] if successor else None,
                any_target_handoff_realized=successor['any_target_realized'] if successor else None)


def scan_episode(rows, meta):
    n = meta['steps']
    assert sorted(rows) == list(range(n)), (meta['episode'], sorted(rows))
    rows = [rows[i] for i in range(n)]
    prefix = hashlib.sha256()
    starts, calls = [], []
    for i, row in enumerate(rows):
        sk, native, obs = row['skill'], row['native'], row['obs']
        assert sk['step'] == native['step'] - 1 == i
        assert sk['game_loop'] == native['game_loop'] == obs['state']['game_loop'] == native['feedback']['from_game_loop']
        assert bool(native['terminated']) == (i == n-1)
        row['attacks'] = attacks(row)
        prefix.update(hashlib.sha256(canonical(obs)).digest())
        row['pre_digest'] = prefix.hexdigest()
        prefix.update(hashlib.sha256(canonical(native['actions'])).digest())
        if requested(sk):
            starts.append(i)
        if executed(sk):
            calls.append(i)
    first = anchor(rows, starts[0], meta) if starts else None
    invoked = first if starts and calls and starts[0] == calls[0] else (anchor(rows, calls[0], meta) if calls else None)
    result = {k: meta[k] for k in ('episode','scenario_sha256','initial_state_sha256','outcome','steps')}
    reassigned_windows = [
        {'decision':i, 'reassigned_supporters':r['skill']['mechanism']['reassigned_supporters'],
         'native_actions':r['native']['actions']}
        for i,r in enumerate(rows) if r['skill'].get('mechanism',{}).get('reassigned_supporters')]
    result.update(role_reassignments=reassigned_windows, request_decisions=starts, executed_decisions=calls, veto_decisions=[i for i in starts if i not in calls],
                  first_request=first, first_executed=invoked)
    trace = [(r['pre_digest'],r['native']['actions'],r['skill']['skill']) for r in rows]
    return result, trace


def scan_arm(path):
    manifest, summary, run, episodes = [read(path / f'{n}.json') for n in ('manifest','summary','run','episodes')]
    manifest_hash = manifest['sha256']
    assert manifest_hash == hashlib.sha256(canonical({k:v for k,v in manifest.items() if k != 'sha256'})).hexdigest()
    assert run['manifest_sha256'] == summary['manifest_sha256'] == manifest_hash
    n = len(episodes)
    assert summary['status']=='complete' and summary['completed_episodes'] == summary['expected_episodes'] == len(manifest['episodes']) == n
    results, logs, raw, started = {}, {}, None, None
    sidecar_path = STUDY/'arms'/'historical_mechanisms.json'
    use_sidecar = path == STUDY/'arms'/'development'/'P0_K0'
    sidecar = {(w['episode'],w['step']):w['mechanism'] for w in read(sidecar_path)} if use_sidecar else {}
    if use_sidecar:
        assert len(sidecar) == sum(e['steps'] for e in episodes)
    for line in (path / 'events.jsonl').open():
        e = json.loads(line)
        kind = e['event']
        if kind=='episode_started':
            assert raw is None
            started, raw = e, {}
        elif kind=='episode_completed':
            i=e['episode']
            assert started is not None and i == started['episode'] == len(results)+1
            meta=episodes[i-1]
            record = manifest['episodes'][i-1]
            assert record['index'] == i-1 and hashlib.sha256(canonical(record['episode_config'])).hexdigest() == record['sha256']
            assert all(e[k] == meta[k] for k in meta) and meta['scenario_sha256'] == manifest['episodes'][i-1]['sha256']
            assert all(started[k] == meta[k] for k in ('scenario_sha256','initial_state_sha256'))
            assert (path/'replays'/Path(meta['replay']).name).stat().st_size>0
            results[i], logs[i] = scan_episode(raw,meta)
            raw, started = None,None
        elif kind in ('skill_observation','skill_step','step','skill_terminated'):
            assert raw is not None and started['episode'] == e['episode']
            i = e['step'] - int(kind == 'step')
            row=raw.setdefault(i,{})
            key={'skill_observation':'obs','skill_step':'skill','step':'native','skill_terminated':'end'}[kind]
            assert key not in row
            if use_sidecar and key == 'skill':
                assert 'mechanism' not in e
                e['mechanism'] = sidecar.pop((e['episode'],i))
            row[key]=e['payload'] if key=='obs' else (e['reason'] if key=='end' else e)
    assert not sidecar
    assert len(results)==n and raw is None and len(list((path/'replays').glob('*.SC2Replay')))==n
    counts = Counter(r['outcome'] for r in results.values())
    assert all(counts[k]==v for k,v in summary['outcomes'].items()) and sum(counts.values())==sum(summary['outcomes'].values())
    fixed_runtime = {k: run[k] for k in ('versions','native_teacher_control','method','skill_parameters','source_hashes',
                                          'skill_source_hashes','env_args','observation_protocol')}
    historical_source = {'offline_historical_mechanism_sidecar_sha256':digest(sidecar_path)} if use_sidecar else {}
    return {**historical_source,'shared_runtime_sha256':hashlib.sha256(canonical(fixed_runtime)).hexdigest(),'manifest_sha256':manifest_hash,'artifacts':{n:digest(path/n) for n in ('manifest.json','episodes.json','events.jsonl','summary.json','run.json')},
            'episodes':list(results.values())}, logs


def wilson(success, n):
    if not n:
        return None
    z = 1.959963984540054
    p = success/n
    scale = 1+z*z/n
    mid = (p+z*z/(2*n))/scale
    radius = z*math.sqrt(p*(1-p)/n+z*z/(4*n*n))/scale
    return [round(max(mid-radius, 0), 5), round(min(mid+radius, 1), 5)]


def state_name(row, anchor_name, metric):
    ref = row[anchor_name]
    if ref is None:
        return 'no_anchor'
    value = ref[metric]
    return {True:'true', False:'false', None:'unknown'}[value]


def route_strata(refs):
    report = {}
    for label in ('yes','no','unknown'):
        group = [r for r in refs if {True:'yes',False:'no',None:'unknown'}[r['has_lower_exposure_move']] == label]
        metrics = {}
        for metric in ('accepted_lower_exposure_move','survived_risk','survived_and_lower_exposure','handoff_realized'):
            yes = sum(r[metric] is True for r in group)
            no = sum(r[metric] is False for r in group)
            metrics[metric] = dict(true=yes, false=no, unknown=len(group)-yes-no)
        report[label] = dict(episodes=len(group), fewer_than_three_episodes=len(group)<3, metrics=metrics)
    return report


def summarize(rows):
    n = len(rows)
    report = {'scheduled_complete_episodes':n,
              'outcomes':dict(Counter(r['outcome'] for r in rows)),
              'episodes_with_reassigned_supporters':sum(bool(r['role_reassignments']) for r in rows),
              'total_role_reassignment_steps':sum(len(r['role_reassignments']) for r in rows),
              'request_count_dist_per_episode':dict(Counter(len(r['request_decisions']) for r in rows)),
              'executed_count_dist_per_episode':dict(Counter(len(r['executed_decisions']) for r in rows)),
              'veto_count_dist_per_episode':dict(Counter(len(r['veto_decisions']) for r in rows))}
    for name in ('first_request','first_executed'):
        refs=[r[name] for r in rows if r[name] is not None]
        metrics={}
        for metric in METRICS:
            counts=Counter({k:0 for k in ('true','false','unknown','no_anchor')})
            counts.update(state_name(r,name,metric) for r in rows)
            observed=counts['true']+counts['false']
            metrics[metric]={'counts':dict(counts),'observed_n':observed,'wilson95_observed':wilson(counts['true'],observed)}
        def pooled(key):
            c=Counter()
            for r in refs:
                c.update(r[key])
            return dict(c)
        report[name]=dict(anchored_episodes=len(refs), metrics=metrics, by_predicted_lower_exposure_route=route_strata(refs), support_entry_pooled=pooled('support_entry'),
                          support_invocation_pooled=pooled('support_invocation'),
                          repeated_invocation_episodes=sum(len(r['executed_decisions'])>1 for r in rows),
                          terminal_before_next_boundary=sum(r['terminal_before_next_boundary'] for r in refs),
                          risk_endpoint_missing=sum(not r['risk_endpoint_available'] for r in refs),
                          risk_changed_visible_roster=sum(r['risk_visible_roster_equal'] is False for r in refs),
                          noncover_at_anchor=sum(not r['executed_cover'] for r in refs),
                          reasons=dict(Counter(r['ended_by'] for r in refs)))
    return report


@lru_cache(maxsize=None)
def bootstrap(deltas):
    if not deltas:
        return None
    n=len(deltas)
    rng=random.Random(20261118)
    means=sorted(sum(rng.choices(deltas,k=n))/n for _ in range(10000))
    def quantile(fraction):
        pos=fraction*(len(means)-1)
        low=int(pos)
        return round(means[low]+(pos-low)*(means[min(low+1,len(means)-1)]-means[low]),5)
    return [quantile(.025),quantile(.975)]


@lru_cache(maxsize=None)
def marginal_exact_upper(k, n):
    """One-sided 98.75% Clopper-Pearson limit for a discordance probability.

    Four one-sided intervals use Bonferroni to cover both directional rates
    simultaneously at >=95%; differencing them gives a conservative paired RD.
    """
    if k == n:
        return 1.0
    lo, hi = 0.0, 1.0
    for _ in range(60):
        p = (lo+hi)/2
        cdf = sum(math.comb(n,i) * p**i * (1-p)**(n-i) for i in range(k+1))
        if cdf > .0125:
            lo = p
        else:
            hi = p
    return hi


def exact_rate_difference(deltas):
    n = len(deltas)
    if not n:
        return None
    plus, minus = deltas.count(1), deltas.count(-1)
    low_plus, high_plus = 1-marginal_exact_upper(n-plus,n), marginal_exact_upper(plus,n)
    low_minus, high_minus = 1-marginal_exact_upper(n-minus,n), marginal_exact_upper(minus,n)
    return [round(low_plus-high_minus,5),round(high_plus-low_minus,5)]


def difference(deltas):
    n=len(deltas)
    return {'paired_observed':n, 'candidate_minus_reference':round(sum(deltas)/n,5) if n else None,
            'paired_episode_bootstrap95':bootstrap(tuple(sorted(deltas))),
            'paired_exact_conservative95':exact_rate_difference(deltas),
            'fewer_than_three_comparable_games':n<3}


def paired(reference,candidate,ref_log,cand_log):
    assert reference['manifest_sha256']==candidate['manifest_sha256']
    assert reference['shared_runtime_sha256']==candidate['shared_runtime_sha256']
    ra,rb=reference['episodes'],candidate['episodes']
    assert len(ra)==len(rb)
    cases=[]
    for a,b in zip(ra,rb):
        assert all(a[k]==b[k] for k in ('episode','scenario_sha256','initial_state_sha256'))
        t=a['episode']
        ta,tb=ref_log[t],cand_log[t]
        firsta,firstb=a['first_request'],b['first_request']
        diffs=[i for i,(x,y) in enumerate(zip(ta,tb)) if x[1]!=y[1]]
        diff=diffs[0] if diffs else None
        shared=None if not firsta or not firstb else firsta['prefix_and_current_observation_sha256']==firstb['prefix_and_current_observation_sha256']
        def memory(row):
            return (row.get('mechanism') or {}).get('base_memory_before_select_sha256') if row else None
        ma,mb=memory(firsta),memory(firstb)
        if ma is not None and mb is not None:
            equal_memory=ma==mb
        else:
            equal_memory=None
        cases.append(dict(episode=t, scenario_sha256=a['scenario_sha256'], reference_outcome=a['outcome'],candidate_outcome=b['outcome'],
                          first_request_same_observed_prefix=shared, first_request_manager_memory_equal=equal_memory,
                          first_joint_action_difference=diff, first_action_difference_observed_prefix_equal=ta[diff][0]==tb[diff][0] if diff is not None else None,
                          first_action_pair=[ta[diff][1],tb[diff][1]] if diff is not None else None,
                          first_skill_difference=next((i for i,(x,y) in enumerate(zip(ta,tb)) if x[2]!=y[2]),None),
                          common_length_joint_action_differences=len(diffs), complete_joint_action_trajectories_equal=not diffs and len(ta)==len(tb)))
    deltas=[int(b['outcome']=='win')-int(a['outcome']=='win') for a,b in zip(ra,rb)]
    discordant=sum(bool(x) for x in deltas)
    lower=min(deltas.count(1),deltas.count(-1))
    exact=min(1.0,2*sum(math.comb(discordant,i) for i in range(lower+1))/2**discordant)
    wins={**difference(deltas),'both_win':sum(a['outcome']==b['outcome']=='win' for a,b in zip(ra,rb)),
          'both_nonwin':sum(a['outcome']!='win' and b['outcome']!='win' for a,b in zip(ra,rb)),
          'candidate_only_win':deltas.count(1),'reference_only_win':deltas.count(-1),'mcnemar_exact_two_sided_p':exact}
    metrics={}
    for name in ('first_request','first_executed'):
        results={}
        for metric in METRICS:
            joint=Counter()
            ds=[]
            shared_ds=[]
            for a,b in zip(ra,rb):
                fa,fb=state_name(a,name,metric),state_name(b,name,metric)
                joint[fa+' -> '+fb]+=1
                if fa in ('true','false') and fb in ('true','false'):
                    delta=int(fb=='true')-int(fa=='true')
                    ds.append(delta)
                    if a[name]['prefix_and_current_observation_sha256']==b[name]['prefix_and_current_observation_sha256']:
                        shared_ds.append(delta)
            results[metric]={'joint_reference_to_candidate':dict(joint), **difference(ds),
                             'identical_observed_prefix_only':difference(shared_ds)}
        metrics[name]=results
    return dict(full_game=wins, metrics=metrics, cases=cases)


def interactions(arm_data):
    families = sorted({n.rsplit('_',1)[0] for n in arm_data if n.endswith(('_K0','_K1'))})
    out = {}
    for p0,p1 in combinations(families,2):
        cells = [p+'_K'+str(k) for k in (0,1) for p in (p0,p1)]
        if not all(c in arm_data for c in cells):
            continue
        rows = [arm_data[c]['episodes'] for c in cells]
        cases = []
        for quartet in zip(*rows):
            assert len({(r['episode'],r['scenario_sha256'],r['initial_state_sha256']) for r in quartet}) == 1
            win = [int(r['outcome']=='win') for r in quartet]
            cases.append(dict(episode=quartet[0]['episode'], wins_by_arm=dict(zip(cells,win)),
                              plan_difference_K0=win[1]-win[0], plan_difference_K1=win[3]-win[2],
                              interaction=(win[3]-win[2])-(win[1]-win[0])))
        ds = [r['interaction'] for r in cases]
        out[f'({p1} minus {p0}) on K1 minus K0'] = {
            'paired_scenarios':len(cases), 'episodes':cases,
            'mean_difference_of_plan_effects':sum(ds)/len(ds),
            'paired_episode_bootstrap95':bootstrap(tuple(sorted(ds))),
        }
    return out


def audit(split, names):
    arm_dir=STUDY/'arms'/split
    arm_data, logs, arm_summaries = {}, {}, {}
    if not names:
        names=sorted(d.name for d in arm_dir.iterdir() if d.is_dir() and (d/'summary.json').is_file()
                     and read(d/'summary.json').get('status')=='complete') if arm_dir.is_dir() else []
    if not names:
        raise ValueError(f'No complete native arms for {split}.')
    names=sorted(names,key=lambda s: (s.split('_')[0]!='P0',s.split('_')[0],s))
    for name in names:
        arm_data[name], logs[name]=scan_arm(arm_dir/name)
        arm_summaries[name]=summarize(arm_data[name]['episodes'])
    comparisons={}
    for a,b in combinations(names,2):
        comparisons[f'{b} minus {a}']=paired(arm_data[a],arm_data[b],logs[a],logs[b])
    base={'split':split,'metric_contract_sha256':CONTRACT_SHA,'complete_arms':names,
          'audit_script_sha256':digest(Path(__file__))}
    save(f'{split}_episodes.json',{**base,'arms':arm_data})
    save(f'{split}_paired.json',{**base,'comparisons':comparisons,'factorial_outcomes':interactions(arm_data)})
    save(f'{split}_capabilities.json',{**base,'arms':arm_summaries,
         'paired_outcomes':{k:v['full_game'] for k,v in comparisons.items()}})
    return arm_summaries


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('split',choices=('development','fresh'))
    parser.add_argument('arms',nargs='*',help='Complete native arm directories; default is all complete.')
    args=parser.parse_args()
    if digest(HERE/'metric_contract.json')!=CONTRACT_SHA:
        raise ValueError('Metric contract hash differs from frozen version.')
    result=audit(args.split,args.arms)
    print(json.dumps({k:v['outcomes'] for k,v in result.items()}))
