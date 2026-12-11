"""Native trace checks for the Protoss forward screen, covering withdrawal and counterattack."""
import argparse
from collections import Counter
import gzip
import hashlib
import json
from math import dist
from pathlib import Path

HERE = Path(__file__).resolve().parent
EVAL = HERE.parent / 'eval'
RADIUS = {4: 1., 73: .5, 74: .625}
REACH = {4: 7., 73: .1001, 74: 6.}
SIGHT = {4: 10., 73: 9., 74: 10.}
DIRECTIONS = {2: (0, 1), 3: (0, -1), 4: (1, 0), 5: (-1, 0)}
PHASES = {'baseline', 'scout', 'screen', 'withdraw', 'counter'}


def read(path):
    return json.loads(path.read_text())


def game(split, arm, index):
    directory = EVAL / 'games' / split / arm / f'{index:03d}'
    attempt = directory / str(read(directory / 'completion.json')['attempt'])
    outcome = read(attempt / 'result.json')
    source = attempt / 'trace.jsonl.gz'
    assert hashlib.sha256(source.read_bytes()).hexdigest() == outcome['trace_sha']
    with gzip.open(source, 'rt') as stream:
        rows = [json.loads(line) for line in stream]
    assert rows[-1]['done'] and len(rows) == outcome['episode']['steps']
    return outcome['episode'], rows


def can_reach(attacker, defender):
    kind, target_kind = attacker[0], defender[0]
    return dist(attacker[1], defender[1]) <= REACH[kind] + RADIUS[kind] + RADIUS[target_kind]


def public_threats(row, actor):
    unit = row['allies'].get(actor)
    if not unit:
        return set()
    return {key for key, enemy in row['visible_enemies'].items() if can_reach(enemy, unit)}


def option(row, actor, target):
    if actor not in row['allies'] or target not in row['visible_enemies']:
        return False
    return (row['masks'][int(actor[1:])][6 + int(target[1:])]
            and can_reach(row['allies'][actor], row['visible_enemies'][target]))


def recent_loss(rows,idx,actor):
    if idx<1 or actor not in rows[idx-1]['allies'] or actor not in rows[idx]['allies']:
        return 0.
    old=rows[idx-1]['allies'][actor]; new=rows[idx]['allies'][actor]
    return sum(max(0.,old[j]-new[j]) for j in (2,3))


def zealot_endpoint(unit,action):
    dx,dy = DIRECTIONS.get(action,(0,0))
    return (unit[1][0]+dx*1.125,unit[1][1]+dy*1.125)


def projected_incoming(row,actor,action):
    unit=row['allies'][actor]
    projected=list(unit)
    projected[1]=zealot_endpoint(unit,action)
    return [e for e,v in row['visible_enemies'].items() if can_reach(v,projected)]


def fired(row, following, actor):
    if not following or actor not in following['allies']:
        return False
    previous = row['allies'][actor][4]
    current = following['allies'][actor][4]
    return current > max(0., previous - 8.) + .25


def submitted_move(row, following, actor):
    index = int(actor[1:]); action = row['actions'][index]
    if row['native'][index] != 'accepted' or action not in DIRECTIONS:
        return False
    if not following or actor not in following['allies']:
        return False
    (x, y), (xx, yy) = row['allies'][actor][1], following['allies'][actor][1]
    dx, dy = DIRECTIONS[action]
    return (xx - x) * dx + (yy - y) * dy > .05


def public_withdraw_guard(row, owner, partners):
    """Recompute the proposed route from rounded public coordinates and native unit speed."""
    unit=row['allies'][owner]; action=row['actions'][int(owner[1:])]
    threats=public_threats(row,owner); foes=row['visible_enemies']
    result=dict(front_legality=False, predicted_separation_gain=None, predicted_support_gap=None,
                ready_fire_orders_at_threat=[], pressure=len(threats))
    if action not in DIRECTIONS or not threats or not partners:
        return result
    pos=unit[1]
    # The role contract binds a Zealot. Native speed 2.25 / 16 loops, eight-loop decision.
    dest=zealot_endpoint(unit,action)
    distances=[foes[e][1] for e in threats]
    gain=support_gap(dest,distances)-support_gap(pos,distances)
    primary=partners[0]; ally=row['allies'][primary]
    gap=dist(dest,ally[1]); hits=[]
    for k in partners:
        j=int(k[1:]); order=row['actions'][j]; target=f'e{order-6}'
        if (order>=6 and target in threats and option(row,k,target)
                and row['allies'][k][4]<=2.005):
            hits.append(k)
    bound=row['tactic']['target']; target=foes[bound][1] if bound in foes else None
    bound_gain=dist(dest,target)-dist(pos,target) if target is not None else None
    result.update(front_legality=gain>=.995 and gap<=REACH[ally[0]]+1.005,
                  predicted_separation_gain=round(gain,3),predicted_support_gap=round(gap,3),
                  bound_gain=round(bound_gain,3) if bound_gain is not None else None,
                  second_version_route_guard=bound_gain is not None and bound_gain>.008 and gap<=REACH[ally[0]]+1.005,
                  ready_fire_orders_at_threat=hits)
    return result


def counter_basis(rows, index, owner, cover):
    row=rows[index]
    pressure=[]
    for frame in rows[max(0,index-2):index+1]:
        pressure.append(len(public_threats(frame,owner)) if owner in frame['allies'] else None)
    after_withdraw=any(r['tactic']['phase']=='withdraw' and r['tactic']['owner']==owner for r in rows[:index])
    # The native adapter exposes no enemy cooldown or death confirmation.
    alive=len(row['allies']); front_hp=health(row,owner); cds=[row['allies'][k][4] for k in cover if k in row['allies']]
    return dict(after_withdraw=after_withdraw,pressure_last3=pressure,own_alive=alive,owner_hp=front_hp,
                cover_cooldowns=cds,actual_visible_basis=after_withdraw and len(pressure)==3 and
                all(p is not None and p<=1 for p in pressure) and alive>=3 and front_hp>=75 and any(cd<=2.005 for cd in cds))


def retreat_opportunity(row,owner,cover):
    allies=row['allies']; threats=public_threats(row,owner); unit=allies[owner]
    if not threats or not cover:
        return None
    if len(threats)<2 and not (unit[2]<35 or (unit[3]==0 and unit[2]<50)):
        return None
    enemy_positions=[row['visible_enemies'][enemy][1] for enemy in threats]
    pos=unit[1]; nearest=support_gap(pos,enemy_positions); options=[]
    primary=allies[cover[0]]
    for action,(dx,dy) in DIRECTIONS.items():
        if not row['masks'][int(owner[1:])][action]:continue
        dest=(pos[0]+dx*1.125,pos[1]+dy*1.125)
        if dist(dest,primary[1])>REACH[primary[0]]+1.005:continue
        options.append(support_gap(dest,enemy_positions)-nearest)
    possible=any(option(row,k,e) for k in cover for e in threats)
    ready=any(allies[k][4]<=2.005 and option(row,k,e) for k in cover for e in threats)
    return dict(threatened=1,legal_cover=int(possible),ready_cover=int(ready),route_gain=int(max(options,default=0)>=.995),
                both=int(ready and max(options,default=0)>=.995))


def health(row, actor):
    unit = row['allies'].get(actor)
    return sum(unit[2:4]) if unit else 0.


def compare_prefix(before, after):
    for index, (old, new) in enumerate(zip(before, after)):
        assert old['before'] == new['before'] and old['masks'] == new['masks']
        if old['actions'] != new['actions']:
            return index
    assert len(before) == len(after)
    return None


def support_gap(point, positions):
    return min((dist(point, partner) for partner in positions), default=None)


def zealot_sightings(rows):
    seen = set()
    result = Counter()
    for row in rows:
        for enemy in sorted(set(row['visible_enemies']) - seen):
            xy = row['visible_enemies'][enemy][1]
            observers = [u[0] for u in row['allies'].values() if dist(xy,u[1]) < SIGHT[u[0]]]
            result['all'] += 1
            if observers and all(kind == 73 for kind in observers):
                result['zealot_only'] += 1
        seen.update(row['visible_enemies'])
    return result


def retreat_metrics(rows, start, end, owner):
    moved, covered, any_cover, changed = [], [], [], []
    counters = Counter(); details = []
    for idx in range(start, end):
        row = rows[idx]; t = row['tactic']; following = rows[idx+1] if idx+1 < len(rows) else None
        threats = public_threats(row, owner); i = int(owner[1:]); old = t['base_orders']; pos = row['allies'][owner][1]
        if not following: counters['no_next_observation'] += 1
        if not threats: counters['no_current_attacking_envelope'] += 1
        partners = [k for k in t['cover'] if k != owner and k in row['allies'] and row['allies'][k][0] in (4,74)]
        if not partners: counters['no_designated_ranged_cover'] += 1
        for k in partners:
            counters['ranged_assigned_actor_frames'] += 1
            counters['ranged_geometrically_threatened_actor_frames'] += bool(public_threats(row,k))
            if following:
                counters['ranged_observed_hp_loss_actor_frames'] += health(following,k)<health(row,k)
        cover_positions = [row['allies'][k][1] for k in partners]
        owner_move = submitted_move(row, following, owner)
        retreat = False
        if owner_move:
            dest = following['allies'][owner][1]
            old_gap, new_gap = support_gap(pos, cover_positions), support_gap(dest, cover_positions)
            closest_enemies = [row['visible_enemies'][e][1] for e in threats]
            away = bool(closest_enemies and support_gap(dest, closest_enemies) - support_gap(pos, closest_enemies) > .05)
            retreat = bool((old_gap is not None and old_gap - new_gap > .05) or away)
            if retreat: moved.append(idx)
        if row['actions'][i] in DIRECTIONS: counters['owner_ordered_move'] += 1
        if owner_move: counters['owner_moved_in_submitted_direction'] += 1
        if retreat: counters['owner_measured_retreat'] += 1
        shooters, opportunities = [], []
        for k in partners:
            j = int(k[1:]); a = row['actions'][j]
            if any(option(row,k,e) for e in threats) and row['allies'][k][4] <= 8:
                opportunities.append(k)
            if a < 6 or row['native'][j] != 'accepted':continue
            e = f'e{a-6}'
            if fired(row, following, k):
                any_cover.append(idx)
                if e in threats:
                    shooters.append(k)
                    current_target = following['visible_enemies'].get(e)
                    if current_target is None:
                        counters['fired_target_unseen_next'] += 1
                    else:
                        change = sum(row['visible_enemies'][e][2:4])-sum(current_target[2:4])
                        counters['fired_target_visible_next'] += 1
                        counters['fired_target_lost_hp_next'] += change>0
        if opportunities:counters['ranged_ready_to_cover']+=1
        if shooters:covered.append(idx)
        if opportunities and not shooters:counters['ready_cover_unverified'] += 1
        recomputed=public_withdraw_guard(row,owner,partners)
        counters['front_full_at_withdraw']+=health(row,owner)>=149.995
        if recomputed.get('second_version_route_guard'):counters['recomputed_bound_route_guard']+=1
        if recomputed['predicted_separation_gain'] is not None and recomputed['predicted_separation_gain']<=0:
            counters['nearest_envelope_no_increase_despite_bound_route']+=1
        previous_hp=health(rows[idx-1],owner) if idx and owner in rows[idx-1]['allies'] else health(row,owner)
        counters['front_full_without_recent_loss_at_withdraw']+=(health(row,owner)>=149.995 and previous_hp<=health(row,owner))
        if recomputed['front_legality']:counters['recomputed_first_version_route_guard']+=1
        if recomputed['ready_fire_orders_at_threat']:counters['recomputed_ready_cover_order']+=1
        if old[i] != row['actions'][i] or any(old[int(k[1:])] != row['actions'][int(k[1:])] for k in partners): changed.append(idx)
        details.append(dict(step=row['step'],owner_order=row['actions'][i],owner_position_changed=owner_move,
                            retreat=retreat,threats=sorted(threats),ready_cover=opportunities,
                            ranged_shots_at_threat=shooters,all_ranged_ordered=partners,public_rule_check=recomputed))
    joined = {(m,c) for m in moved for c in covered if abs(m-c)<=1}
    n = min(start+4,len(rows)-1)
    return dict(start=rows[start]['step'],end=rows[end-1]['step'],owner=owner,frames=end-start,counts=dict(counters),
                owner_hp_start=health(rows[start],owner),owner_hp4=health(rows[n],owner) if n==start+4 else None,
                threats_start=len(public_threats(rows[start],owner)),threats4=len(public_threats(rows[n],owner)) if n==start+4 and owner in rows[n]['allies'] else None,
                move_frames=len(moved),ranged_shot_frames=len(set(any_cover)),threat_cover_frames=len(covered),
                same_frame=any(m==c for m,c in joined),adjacent=bool(joined),
                orders_changed=bool(changed),joint_role_orders_changed=any(m in changed or c in changed for m,c in joined),decision_frames=details)


def audit_game(split, arm, index):
    base, old = game(split,'split_muster',index); ep, rows = game(split,arm,index)
    assert base['initial_state_sha256'] == ep['initial_state_sha256']
    first = compare_prefix(old, rows)
    counts, phases = Counter(),Counter(); reasons = Counter(); violations=[]; scout_views=[]; retreats=[]; counters=[]
    seen=set(); prior_visible=set(); last_phase=None; active=None; last_owner=None; last_advance={}
    counter_clock=None;recent_pair=None; independent_low=0
    for i,row in enumerate(rows):
        t=row['tactic']; phase=t['phase']; a=row['actions']; b=t['base_orders']; allies=row['allies']; foes=row['visible_enemies']; owner=t['owner']; scout=t['scout']
        assert all(row['masks'][k][a[k]] and row['masks'][k][b[k]] for k in range(5))
        assert phase in PHASES and len(b)==5 and len(set(t['cover']))==len(t['cover'])
        if first is None or i<=first:assert old[i]['actions']==b,(split,index,i+1,'split_muster shadow differs pre-branch')
        if owner is not None and owner not in allies:violations.append([row['step'],'dead/absent owner'])
        if scout is not None and (scout not in allies or allies[scout][0]!=73):violations.append([row['step'],'invalid bound scout'])
        if any(k not in allies or allies[k][0] not in (4,74) for k in t['cover']):violations.append([row['step'],'invalid ranged cover'])
        if t['target'] is not None and t['target'] not in foes:violations.append([row['step'],'target outside team vision'])
        if a!=b:counts['steps_action_changed']+=1;counts['changes_in_'+phase]+=1
        if scout in allies:
            opp=retreat_opportunity(row,scout,[k for k in t['cover'] if k in allies])
            if opp:
                for key,value in opp.items():counts['withdraw_opportunity_'+key]+=value
        if phase=='baseline' and a!=b: violations.append([row['step'],'fallback changes order'])
        phases[phase]+=1;reasons[t['trigger']]+=1
        if phase=='withdraw' and owner is None:violations.append([row['step'],'withdraw without owner'])
        pair=(owner,tuple(t['cover']))
        if (pair!=recent_pair or (counter_clock is not None and i-counter_clock>12) or
                (arm=='screen_refined' and recent_loss(rows,i,owner)>0)):
            counter_clock=None; independent_low=0
        if counter_clock is not None and owner in allies:
            counts['post_withdraw_frames_within_12']+=1
            independent_low=independent_low+1 if foes and len(public_threats(row,owner))<=1 else 0
            if independent_low>=3:
                counts['post_withdraw_frames_3low']+=1
                if len(allies)>=3 and health(row,owner)>=75:
                    counts['post_withdraw_frames_3low_team_fit']+=1
                    ready=[k for k in t['cover'] if k in allies and allies[k][4]<=2.005]
                    if ready: counts['post_withdraw_frames_3low_team_fit_ranged_ready']+=1
                    if any(option(row,k,e) and row['masks'][int(owner[1:])][6+int(e[1:])]
                           for k in ready for e in foes):
                        counts['post_withdraw_frames_all_reentry_opportunities']+=1
            if phase=='counter' and independent_low<3:
                violations.append([row['step'],'counter lacked consecutive visible low pressure after withdrawal'])
        if phase=='counter':
            if counter_clock is None: violations.append([row['step'],'counter lacks unexpired withdrawal history'])
            counter_clock=None; independent_low=0
        if phase=='withdraw':
            counter_clock=i; independent_low=0
        recent_pair=pair
        if active is not None and (phase!='withdraw' or owner!=last_owner):
            retreats.append(retreat_metrics(rows,active,i,last_owner));active=None
        if phase=='withdraw' and owner in allies and active is None: active=i;last_owner=owner
        following = rows[i+1] if i+1<len(rows) else None
        if phase=='scout' and scout in allies:
            j=int(scout[1:]); cover=[k for k in t['cover'] if k in allies and k!=scout]
            if a[j] in DIRECTIONS and submitted_move(row,following,scout):
                destiny=following['allies'][scout][1]
                if dist(destiny,[16,16]) < dist(allies[scout][1],[16,16])-.05:
                    counts['scout_moved_toward_map_center']+=1
                    if a[j]!=b[j]: counts['scout_new_order_moved_toward_map_center']+=1
                    last_advance[scout]=i
                    if min((dist(following['allies'][k][1],destiny) for k in cover if k in following['allies']),default=999.)<=3.05:
                        counts['advance_actual_ranged_support_within3']+=1
        for e in sorted(set(foes)-seen):
            observers=[k for k,u in allies.items() if dist(u[1],foes[e][1]) < SIGHT[u[0]]];ranged=[k for k in observers if allies[k][0]!=73]
            counts['first_enemy_sightings']+=1
            if not ranged and any(allies[k][0]==73 for k in observers): counts['first_seen_by_zealots_only']+=1
            if scout in observers:
                counts['scout_observed_new_enemy']+=1
                if len(observers)==1:
                    counts['scout_exclusive_first_sighting']+=1
                    if scout in last_advance and 1<=i-last_advance[scout]<=2:
                        counts['scout_exclusive_after_prior_advance_2steps']+=1
                    scout_views.append([row['step'],scout,e])
        seen.update(foes)
        if phase in ('scout','screen') and scout in allies:
            threats=public_threats(row,scout)
            if threats:
                covered=[k for k in t['cover'] if k in allies and any(option(row,k,e) for e in threats)]
                counts['front_threatened_screen_frames']+=1
                if covered:counts['screen_back_in_reach_frames']+=1
                safe=[k for k in covered if not public_threats(row,k)]
                if safe:counts['screen_safe_back_in_reach_frames']+=1
                if any(option(row,scout,e) and any(option(row,k,e) for k in safe) for e in threats):counts['screen_front_and_safe_back_can_hit_same_threat']+=1
        if phase=='counter' and last_phase!='counter':
            basis=counter_basis(rows,i,owner,t['cover'])
            role_ids=[owner,*t['cover']]
            release=[k for k in role_ids if k in allies and fired(row,following,k)
                     and row['actions'][int(k[1:])]==6+int(t['target'][1:])]
            counts['counter_front_shot']+=owner in release
            counts['counter_ranged_shot']+=any(k in release for k in t['cover'])
            counts['counter_both_actually_fired']+=len(release)==len(role_ids)
            counters.append(dict(step=row['step'],reason=t['trigger'],evidence=t['visible_evidence'],
                                 visible_now=sorted(foes),preceding_visible=sorted(prior_visible),orders_changed=a!=b,
                                 independent_basis=basis,actual_shooters=release))
            if not basis['actual_visible_basis']: violations.append([row['step'],'counter lacks verified visible re-entry basis'])
        last_phase=phase;prior_visible=set(foes)
    if active is not None:retreats.append(retreat_metrics(rows,active,len(rows),last_owner))
    for retreat in retreats:
        for frame in retreat['decision_frames']:
            rule=frame['public_rule_check']
            route=rule['front_legality'] if arm=='screen_command' else rule.get('second_version_route_guard')
            if not route or not rule['ready_fire_orders_at_threat']:
                violations.append([frame['step'],'submitted retreat lacks projected route or legal ready cover'])
            if arm=='screen_refined':
                ix=frame['step']-1; observed=rows[ix]; own=retreat['owner']
                if rule['pressure']<2 or (health(observed,own)>100 and recent_loss(rows,ix,own)<=0):
                    violations.append([frame['step'],'withdrawal lacks two enemies and observed damage or low health'])
                if any(u[4]<=8 and sum(v[2:4])<=30 and option(observed,k,e)
                       for k,u in observed['allies'].items() for e,v in observed['visible_enemies'].items()):
                    violations.append([frame['step'],'withdrawal despite an available finishing opportunity'])
    if arm=='screen_refined':
        for observed in rows:
            t=observed['tactic']; own=t['owner']
            if t['phase']=='screen' and observed['actions']!=t['base_orders']:
                predicted=projected_incoming(observed,own,t['base_orders'][int(own[1:])])
                if health(observed,own)>=120 or not predicted:
                    violations.append([observed['step'],'combat alignment lacks projected pressure and sub-120 front HP'])
    first_data=None
    if first is not None:
        r=rows[first];t=r['tactic'];owner=t['owner']; first_data=dict(step=r['step'],phase=t['phase'],trigger=t['trigger'],old=old[first]['actions'],new=r['actions'],owner=owner)
        if owner in r['allies'] and first+4<min(len(old),len(rows)):
            first_data.update(hp4_old=health(old[first+4],owner),hp4_new=health(rows[first+4],owner))
    return dict(split=split,scene=index,seed=ep['sc2_seed'],old=base['outcome'],new=ep['outcome'],mixed=any(u[0]==73 for u in rows[0]['allies'].values()) and any(u[0]!=73 for u in rows[0]['allies'].values()),
                first_difference=first_data,phases=dict(phases),reasons=dict(reasons),counts=dict(counts),baseline_sightings=zealot_sightings(old),
                scout_views=scout_views,retreats=retreats,counters=counters,violations=violations)


def report(arm,splits):
    games=[]
    for split in splits:
        size=len(read(EVAL/'manifests'/f'{split}.json')['episodes'])
        games.extend(audit_game(split,arm,i) for i in range(1,size+1))
    c=Counter();phases=Counter(); reasons=Counter();retreats=[];counter_reasons=Counter();dev=Counter();old_sightings=Counter()
    for g in games:
        phases.update(g['phases']);reasons.update(g['reasons']);c.update(g['counts']);retreats+=g['retreats']
        old_sightings.update(g['baseline_sightings'])
        counter_reasons.update(t['reason'] for t in g['counters'])
        dev['scenes_with_withdraw']+=bool(g['retreats']);dev['mixed_rosters']+=g['mixed'];dev['scenes_with_first_exclusive_scout_sighting']+=bool(g['scout_views']);dev['scenes_with_counter']+=bool(g['counters'])
        dev['scenes_with_role_order_change_in_joint_withdraw']+=any(x['joint_role_orders_changed'] for x in g['retreats'])
        dev['natural_joint_retreat_episodes']+=any(x['adjacent'] for x in g['retreats']);dev['same_frame_joint_retreat_episodes']+=any(x['same_frame'] for x in g['retreats'])
    withdraw_counts=Counter();
    for r in retreats:withdraw_counts.update(r['counts'])
    violations=[(g['seed'],v) for g in games for v in g['violations']]
    hp4=Counter(); withdrawal_hp4=Counter(); first_withdraw_outcome=Counter()
    for g in games:
        event=g['first_difference']
        if event:
            buckets=[hp4]
            if event['phase']=='withdraw':buckets.append(withdrawal_hp4)
            for bucket in buckets:
                if event.get('hp4_old') is None:
                    bucket['censored']+=1
                else:
                    change=event['hp4_new']-event['hp4_old']
                    bucket['observed']+=1
                    bucket['better' if change>0 else 'worse' if change<0 else 'same']+=1
                    bucket['sum_delta']+=change
        if event and event['phase']=='withdraw':
            outcome=(g['new']=='win')-(g['old']=='win')
            first_withdraw_outcome['gain' if outcome>0 else 'loss' if outcome<0 else 'unchanged_win_indicator']+=1
    out=dict(arm=arm,splits=splits,n=len(games),natural_joint_retreat_episodes=dev['natural_joint_retreat_episodes'],contract_passed=not violations and dev['natural_joint_retreat_episodes']>0,
             contract_threshold='all public and legal roles/orders, at least one contiguous withdrawal with a physical owner retreat and a separately named ranged ally firing at an enemy inside the owner threat envelope, same or adjacent frame',
             phase_frames=phases,transition_reasons=reasons,measures=c,baseline_sightings=old_sightings,episode_counts=dev,withdraw_windows=len(retreats),withdraw_frames=withdraw_counts,counter_entries=counter_reasons,
             protected_hp4_after_first_actual_divergence=hp4,protected_hp4_after_first_divergence_if_withdraw=withdrawal_hp4,
             terminal_flip_by_first_withdrawal=first_withdraw_outcome,
             violations=violations,first_divergence_examples=[g['seed'] for g in games if g['first_difference']][:12],
             pair_net=sum((g['new']=='win')-(g['old']=='win') for g in games),
             gained=sum(g['new']=='win' and g['old']!='win' for g in games),lost=sum(g['old']=='win' and g['new']!='win' for g in games))
    if arm=='screen_refined':
        first_report=HERE/'screen_command_D1_D2_summary.json'
        if 'D1' in splits and 'D2' in splits and first_report.exists():
            reference_count=read(first_report)['phase_frames'].get('withdraw',0)
            new_count=sum(g['phases'].get('withdraw',0) for g in games if g['split'] in ('D1','D2'))
            out['withdrawals_same_D1_D2']=dict(r1=reference_count,r2=new_count,
                relative_change=(new_count-reference_count)/reference_count if reference_count else None)
        verified_shots=sum(x['threat_cover_frames'] for x in retreats)
        n_withdraw=phases['withdraw']
        out['r2_predictions']=dict(hp4_better_fraction=hp4['better']/hp4['observed'] if hp4['observed'] else None,
            target_hp4_better_fraction=.55,verified_fire_fraction=verified_shots/n_withdraw if n_withdraw else None,
            ranged_failure_threshold=.1,counter_entries_per_withdraw_window=len([t for g in games for t in g['counters']])/len(retreats) if retreats else None,
            counter_entries_per_withdraw_game=len([t for g in games for t in g['counters']])/dev['scenes_with_withdraw'] if dev['scenes_with_withdraw'] else None)
    name=arm+'_'+'_'.join(splits)
    for suffix,data in [('summary',out),('games',games)]:
        (HERE/(name+'_'+suffix+'.json')).write_text(json.dumps(data,ensure_ascii=False,indent=2)+'\n')
    print(json.dumps(out,ensure_ascii=False))
    return out

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('arm');p.add_argument('splits',nargs='+');v=p.parse_args();report(v.arm,v.splits)
