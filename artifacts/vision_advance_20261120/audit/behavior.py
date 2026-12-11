"""Reconstruct public fire/support opportunities and native motion in paired SC2 traces."""
import argparse
from collections import Counter, defaultdict
import gzip
import hashlib
import json
from math import dist
from pathlib import Path
import sys

HERE = Path(__file__).resolve().parent
EVAL = HERE.parent / 'eval'
sys.path.insert(0, str(HERE.parents[1] / 'vision_command_20261120' / 'audit'))
from check import DIRECTIONS, SIGHT, compare_prefix, fired, health, option, public_threats, submitted_move


def read_game(split, arm, num):
    game = EVAL / 'games' / split / arm / f'{num:03}'
    attempt = json.loads((game/'completion.json').read_text())['attempt']
    output = game / str(attempt)
    result = json.loads((output/'result.json').read_text())
    path = output/'trace.jsonl.gz'
    assert hashlib.sha256(path.read_bytes()).hexdigest() == result['trace_sha']
    with gzip.open(path, 'rt') as stream:
        rows = [json.loads(line) for line in stream]
    ep = result['episode']
    assert len(rows)==ep['steps'] and ep['complete'] and rows[-1]['done']
    return ep, rows


def number(actor):
    return int(actor[1:])


def action(row, actor):
    return row['actions'][number(actor)]


def ordered(row, actor, target):
    return row['native'][number(actor)]=='accepted' and action(row,actor)==6+number(target)


def hp_loss(rows, i, actor):
    if not i or actor not in rows[i-1]['allies']:
        return False
    before, now = rows[i-1]['allies'][actor], rows[i]['allies'][actor]
    return before[2]>now[2] or before[3]>now[3]


def actor_view(row, actor):
    return {'kind':row['allies'][actor][0], 'hp_shield':health(row,actor),
            'cd':row['allies'][actor][4], 'action':action(row,actor)}


def case_view(ep, rows, old, orig_ep, i):
    row = rows[i]; base = old[i]
    changed = [a for a in row['allies'] if action(row,a)!=action(base,a)]
    assert changed and row['before']==base['before']
    live = row['allies']; fronts = [a for a,u in live.items() if u[0]==73]
    k = i+4
    snapshot = lambda dataset: dict(own_survivors=len(dataset[k]['allies']),
        own_total_hp=sum(health(dataset[k],a) for a in dataset[k]['allies']),
        front_hp={a:health(dataset[k],a) for a in fronts}) if k < len(dataset) else None
    following = rows[i+1] if i+1<len(rows) else None
    old_following = old[i+1] if i+1<len(old) else None
    return dict(seed=ep['sc2_seed'], step=row['step'],old=orig_ep['outcome'],new=ep['outcome'],
        phase=row['tactic']['phase'],changed={a:[action(base,a),action(row,a)] for a in changed},
        injured_fronts=[a for a in fronts if hp_loss(rows,i,a)],
        troops={a:actor_view(row,a) for a in live},old_actions=base['actions'],new_actions=row['actions'],
        visible_enemies=row['visible_enemies'],old_fired=[a for a in live if fired(base,old_following,a)],
        new_fired=[a for a in live if fired(row,following,a)],
        point4_old=snapshot(old),point4_new=snapshot(rows),
        local_candidate_intervention_frames=sum(r['actions']!=r['tactic']['base_orders'] for r in rows))


def sight(row, rows, i, seen, front, rear, scout_advance, scout_new, c):
    for e in row['visible_enemies'].keys()-seen:
        c['first_seen_enemy_events']+=1
        point = row['visible_enemies'][e][1]
        obs = [a for a,u in row['allies'].items() if dist(u[1],point)<SIGHT[u[0]]]
        if not obs or not set(obs).issubset(front):
            continue
        c['first_seen_only_by_zealots']+=1
        if not rear:
            continue
        c['mixed_first_seen_only_by_zealots']+=1
        if len(obs)==1 and obs[0] == row['tactic'].get('scout'):
            c['bound_front_solo_first_sights']+=1
            if 1<=i-scout_advance.get(obs[0],-99)<=2:
                c['bound_front_solo_after_measured_scout_advance_2']+=1
            if 1<=i-scout_new.get(obs[0],-99)<=2:
                c['bound_front_solo_after_changed_scout_advance_2']+=1
        if i+4>=len(rows):
            c['sight_horizon_censored']+=1
            continue
        c['complete_sight_horizons']+=1
        for j in range(i+1,i+5):
            later = rows[j]
            if e not in later['visible_enemies']:
                break
            if any(a in later['allies'] and option(later,a,e) and later['allies'][a][4]<=8 for a in rear):
                c['ready_ranged_can_reach_sighted_enemy_by_4']+=1
                break
    seen.update(row['visible_enemies'])


def measure(rows, candidate):
    c=Counter(); issues=[]; seen=set(); scout_advance={}; scout_new={}; engaged=False
    for i,row in enumerate(rows):
        live,foes,t=row['allies'],row['visible_enemies'],row['tactic']
        front={a for a,u in live.items() if u[0]==73}; rear=set(live)-front
        after=rows[i+1] if i+1<len(rows) else None
        sight(row,rows,i,seen,front,rear,scout_advance,scout_new,c)
        if candidate:
            if front and rear and foes: engaged=True
            if engaged:
                c['postcontact_frames']+=1
                if t.get('phase') not in (('press','cover_fire') if foes else ('pursuit',)):
                    issues.append([row['step'],'postcontact_phase',t.get('phase')])
                for a,u in live.items():
                    spec=t['visible_evidence']['unit_orders'].get(a)
                    if not spec or spec['action']!=action(row,a):
                        issues.append([row['step'],'unaccounted_postcontact_actor',a]);continue
                    if action(row,a) not in DIRECTIONS: continue
                    point=(foes[spec['target']][1] if foes else t['visible_evidence']['pursuit_point'])
                    here=u[1]; amount=2.953125/2 if u[0]==74 else 2.25/2
                    dx,dy=DIRECTIONS[action(row,a)]
                    step=(here[0]+dx*amount,here[1]+dy*amount)
                    if dist(step,point) >= dist(here,point)-.005:
                        issues.append([row['step'],'postcontact_order_does_not_close',a,action(row,a)])
                    c['postcontact_cardinal_orders']+=1
                if t['phase']=='pursuit': c['postcontact_unseen_pursuit_frames']+=1
        if not front or not rear:
            continue
        c['mixed_alive_frames']+=1
        if not foes:
            scout=t.get('scout')
            if t.get('phase')=='scout' and scout in front and submitted_move(row,after,scout):
                if dist(after['allies'][scout][1],[16,16]) < dist(live[scout][1],[16,16])-.05:
                    scout_advance[scout]=i; c['scout_moved_toward_map_center']+=1
                    if action(row,scout)!=t['base_orders'][number(scout)]:
                        scout_new[scout]=i;c['changed_scout_moved_toward_map_center']+=1
            continue
        c['mixed_contact_frames']+=1
        if candidate and t['phase'] not in ('press','cover_fire'):
            issues.append([row['step'],'visible_mixed_contact_phase',t['phase']]); continue
        evidence=t.get('visible_evidence',{}); damaged={z for z in front if hp_loss(rows,i,z)}
        if candidate and set(evidence['damaged_fronts'])!=damaged:
            issues.append([row['step'],'damaged_fronts',sorted(damaged),evidence['damaged_fronts']])
        local_orders=evidence.get('unit_orders',{})
        for a in sorted(live):
            role='front' if a in front else 'rear'; j=number(a); act=action(row,a)
            in_range=any(option(row,a,e) for e in foes)
            if live[a][4]<=8 and in_range:
                c[role+'_ready_on_any_enemy_actor_frames']+=1
                if act>=6 and fired(row,after,a):
                    c[role+'_ready_on_any_enemy_and_fired_actor_frames']+=1
            if act==1:
                c[role+'_hold_with' + ('_legal_shot' if in_range else 'out_legal_shot')]+=1
            if not row['masks'][j][act] or row['native'][j]!='accepted':
                issues.append([row['step'],'illegal_or_unaccepted',a,act]); continue
            if act>=6:
                c[role+'_attack_orders']+=1
                if fired(row,after,a): c[role+'_attack_orders_with_fire']+=1
            elif act in DIRECTIONS:
                c[role+'_cardinal_orders']+=1
                if submitted_move(row,after,a): c[role+'_cardinal_orders_with_directional_motion']+=1
            else: c[role+'_other_orders']+=1
            if candidate and act in DIRECTIONS:
                target=local_orders[a]['target']; px,py=live[a][1]; dx,dy=DIRECTIONS[act]
                amount = 2.953125/2 if live[a][0]==74 else 2.25/2
                src=(px,py); projected=(px+dx*amount,py+dy*amount)
                if target not in foes or dist(projected,foes[target][1]) >= dist(src,foes[target][1])-.005:
                    issues.append([row['step'],'move_not_toward_assigned_enemy',a,target,act]);continue
                c[role+'_projected_advance_to_target']+=1
                if after and a in after['allies']:
                    c[role+'_advance_has_next_position']+=1
                    if dist(after['allies'][a][1],foes[target][1]) < dist(src,foes[target][1])-.05:
                        c[role+'_advance_observed_toward_old_target_position']+=1
        if not damaged: continue
        c['contact_frames_after_front_lost_hp_or_shield']+=1
        byfront={z:public_threats(row,z) for z in damaged}; threats=set().union(*byfront.values())
        if threats: c['damaged_front_with_visible_threat_frames']+=1
        pairs=[(a,e) for a in rear for e in threats if option(row,a,e)]
        if not pairs: continue
        c['damaged_front_with_legal_cover_frames']+=1
        if any(ordered(row,a,e) for a,e in pairs): c['damaged_front_with_cover_order_frames']+=1
        ready=[(a,e) for a,e in pairs if live[a][4]<=8]
        if not ready: continue
        c['ready_cover_opportunity_frames']+=1
        safe=lambda a: not public_threats(row,a)
        if any(safe(a) for a,e in ready): c['ready_safe_cover_opportunity_frames']+=1
        if any(ordered(row,a,e) for a,e in ready): c['ready_cover_opportunity_ordered_frames']+=1
        if after is None:
            c['ready_cover_terminal_frames']+=1;continue
        if all(a not in after['allies'] for a,e in ready):
            c['ready_cover_all_shooters_next_missing_frames']+=1;continue
        c['ready_cover_observable_frames']+=1
        shot_pairs=[(a,e) for a,e in ready if ordered(row,a,e) and fired(row,after,a)]
        if not shot_pairs: continue
        c['confirmed_cover_frames']+=1
        if any(safe(a) for a,e in shot_pairs): c['confirmed_cover_with_safe_shooter_frames']+=1
        if any(health(after,a)<health(row,a) for a,e in shot_pairs):
            c['confirmed_cover_shooter_lost_health_next_frames']+=1
        if any(e in after['visible_enemies'] for a,e in shot_pairs):
            c['cover_target_seen_next_frames']+=1
            if any(e in after['visible_enemies'] and sum(after['visible_enemies'][e][2:4])<sum(foes[e][2:4])
                   for a,e in shot_pairs):
                c['cover_target_lost_health_next_frames']+=1
        covered={z for a,e in shot_pairs for z in damaged if e in byfront[z]}
        if any(action(row,z)>=6 for z in covered): c['confirmed_cover_and_front_attack_order_frames']+=1
        if any(action(row,z)>=6 and fired(row,after,z) for z in covered): c['confirmed_cover_and_front_attack_fired_frames']+=1
        if any(ordered(row,z,e) and fired(row,after,z) for a,e in shot_pairs for z in covered if e in byfront[z]):
            c['confirmed_cover_and_front_fired_same_target_frames']+=1
    c['episodes']=1
    c['episodes_with_confirmed_cover']=int(c['confirmed_cover_frames']>0)
    c['episodes_with_both_front_and_cover_fired']=int(c['confirmed_cover_and_front_attack_fired_frames']>0)
    return c,issues


def audit(splits,limit=None):
    arms=['advance','split_muster','screen_refined']; totals={a:Counter() for a in arms};by={}; examples=[]; issues=[]; byphase=defaultdict(Counter); cooldown_group=Counter(); cooldown_cases=[]
    for split in splits:
        n=len(json.loads((EVAL/'manifests'/(split+'.json')).read_text())['episodes'])
        subset={a:Counter() for a in arms}
        for idx in range(1,min(n,limit or n)+1):
            traces={a:read_game(split,a,idx) for a in arms}
            for a,(ep,rows) in traces.items():
                c,bad=measure(rows,a=='advance'); subset[a].update(c); totals[a].update(c)
                issues.extend([[ep['sc2_seed'],a,item] for item in bad])
            ep,rows=traces['advance'];old_ep,baseline=traces['split_muster'];i=compare_prefix(baseline,rows)
            assert ep['initial_state_sha256']==old_ep['initial_state_sha256']
            if i is not None:
                val=case_view(ep,rows,baseline,old_ep,i); val['split']=split
                diff=(ep['outcome']=='win')-(old_ep['outcome']=='win')
                bucket=byphase[val['phase']]; bucket['games']+=1; bucket['gained']+=diff>0;bucket['lost']+=diff<0
                if val['point4_new'] and val['point4_old']:
                    delta=val['point4_new']['own_total_hp']-val['point4_old']['own_total_hp']
                    bucket['four_step_observed']+=1; bucket['four_step_own_hp_improved']+=delta>0;bucket['four_step_own_hp_worsened']+=delta<0
                actors=val['changed']
                if (val['phase'] in ('press','cover_fire') and all(
                        oldact in DIRECTIONS and newact>=6 and val['troops'][a]['kind'] in (4,74)
                        and val['troops'][a]['cd']>8 for a,(oldact,newact) in actors.items())):
                    cooldown_group['first_difference_games']+=1
                    cooldown_group['gained']+=diff>0;cooldown_group['lost']+=diff<0
                    cooldown_group['actors_switched_to_attack']+=len(actors)
                    cooldown_group['actors_observed_firing_now']+=len(set(actors)&set(val['new_fired']))
                    if val['point4_new'] and val['point4_old']:
                        cooldown_group['complete_four_step_windows']+=1
                        cooldown_group['improved_own_hp4']+=delta>0;cooldown_group['worsened_own_hp4']+=delta<0
                    if diff!=0: cooldown_cases.append((len(actors),val['local_candidate_intervention_frames'],val['seed']))
                if diff and val['phase'] in ('press','cover_fire') and val['point4_old'] and val['point4_new']: examples.append(val)
        by[split]=subset
    selected=[]
    for gain in (False,True):
        pool=[x for x in examples if (x['new']=='win')==gain]
        if pool:
            selected.append(min(pool,key=lambda x:(not x['injured_fronts'], x['local_candidate_intervention_frames'],x['seed'])))
    return dict(splits=splits,counts_by_arm=totals,by_split=by,first_divergence_by_candidate_phase=byphase,
                cases=selected,integrity_violations=issues[:25],integrity_violation_count=len(issues),
                first_difference_only_ranged_cd_over_8_move_to_attack=cooldown_group,
                example_seed_cd_over_8_move_to_attack=min(cooldown_cases)[2] if cooldown_cases else None,
                definitions={'coverage':'A surviving Zealot lost shield or HP in the preceding observed interval. The visible enemy can hit that Zealot by weapon geometry, the ranged ally can submit an in-range native attack and has own pre-action cooldown at most 8 game loops. Observability requires at least one ready ally surviving at the next observation. Fire at nominated threat is inferred from accepted target order plus own cooldown above its no-fire decay; exact attacker and individual damage attribution unavailable.',
                'contact':'All surviving Zealots and ranged allies during mixed live formation with at least one shared visible enemy. Adjacent frames are correlated. Shot rates are descriptive within each arm\'s own trajectories.',
                'sights':'First per-enemy appearance reconstructed from allied observer positions and sight radii. Bound solo sightings following an actual scout advance are temporal association. Scout moves credited only during no contact toward map center. Death/terminal missing observations are not inferred.',
                'movement':'Predicted one-decision cardinal endpoint must strictly close to the assigned visible foe before that foe moves. Physical advance checks own next position against the former foe position. Attack orders can also induce native approach.',
                'cases':'From changed terminal win indicator and contact-first divergences with four following observations in both arms, prefer front damage at decision then fewest total local candidate interventions then seed. Terminal includes subsequent orders.'})


if __name__=='__main__':
    parser=argparse.ArgumentParser();parser.add_argument('splits',nargs='+');parser.add_argument('--limit',type=int);parser.add_argument('--out');args=parser.parse_args()
    report=audit(args.splits,args.limit)
    if args.out: (HERE/args.out).write_text(json.dumps(report,indent=2,ensure_ascii=False)+'\n')
    print(json.dumps({'counts':report['counts_by_arm']['advance'],'violations':report['integrity_violations'][:3]}))
