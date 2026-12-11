"""Audit the one-step rear-follow revision on public SC2 movement and cooldown traces."""
import argparse
from collections import Counter
from math import dist
import json
from pathlib import Path
import sys

HERE = Path(__file__).resolve().parent
sys.path.insert(0,str(HERE.parent))
import behavior as b
from check import DIRECTIONS, RADIUS, REACH, can_reach, compare_prefix, fired, health, option, public_threats, submitted_move
b.EVAL = HERE.parents[1] / 'follow'


def kinds(live):
    return {a for a,u in live.items() if u[0]==73},{a for a,u in live.items() if u[0]!=73}


def counts(rows, revised):
    c=Counter();issues=[]; seen=set()
    for i,row in enumerate(rows):
        t,live,foes=row['tactic'],row['allies'],row['visible_enemies']
        front,rear=kinds(live); details=t['visible_evidence']['unit_orders']; nxt=rows[i+1] if i+1<len(rows) else None
        mixed=bool(front and rear and foes)
        for a in rear:
            if mixed and b.action(row,a)==1:
                c['mixed_contact_ranged_holds']+=1
                if not any(option(row,a,e) for e in foes): c['mixed_contact_ranged_holds_out_of_range']+=1
        if not revised:continue
        changed={f'u{j}' for j,(old,new) in enumerate(zip(t['advance_orders'],row['actions'],strict=True)) if old!=new}
        flagged={a for a,d in details.items() if d.get('intent')=='follow_step'}
        c['all_decision_frames']+=1
        if changed!=flagged: issues.append([row['step'],'intervention_flag_mismatch',sorted(changed),sorted(flagged)])
        if changed: c['follow_frames']+=1
        for a in changed:
            seen.add(a); c['follow_actor_frames']+=1
            j=b.number(a);d=details[a]; rec=d['follow_step']; u=live[a]; act=b.action(row,a); target=d['target']
            if (not (t['phase'] in ('press','cover_fire') and a in rear and target in foes and t['advance_orders'][j]==1
                     and rec['previous_intent']=='hold_blocked' and rec['previous_action']==1 and act in DIRECTIONS
                     and row['masks'][j][act] and row['native'][j]=='accepted') or any(option(row,a,e) for e in foes)):
                issues.append([row['step'],'action_not_safe_follow_scope',a]);continue
            current=public_threats(row,a); dx,dy=DIRECTIONS[act];length=(2.953125 if u[0]==74 else 2.25)*.5
            end=(u[1][0]+dx*length,u[1][1]+dy*length)
            if dist(end,rec['endpoint'])>.003:issues.append([row['step'],'endpoint',a])
            if dist(end,foes[target][1])>=dist(u[1],foes[target][1]):issues.append([row['step'],'nonadvancing',a])
            predicted=set()
            for e,foe in foes.items():
                if dist(end,foe[1]) <= REACH[foe[0]]+RADIUS[foe[0]]+RADIUS[u[0]]:predicted.add(e)
            if predicted-current or predicted!=set(rec['predicted_threats']) or current!=set(rec['previous_threats']):
                issues.append([row['step'],'adds_visible_threat_or_disagrees_with_geometry',a,sorted(current),sorted(predicted),rec]);continue
            c['follow_currently_safe']+=not current
            c['follow_predicted_outside_all_visible']+=not predicted
            c['follow_crossed_front']+=rec['crossed_front']
            if not nxt or a not in nxt['allies']:
                c['following_actor_position_unseen']+=1; continue
            c['following_actor_position_observed']+=1
            mover=nxt['allies'][a]
            c['actually_moved_in_chosen_direction']+=submitted_move(row,nxt,a)
            c['actually_closed_on_old_target_position']+=dist(mover[1],foes[target][1])<dist(u[1],foes[target][1])-.05
            incoming=public_threats(nxt,a); new_from_old=(incoming & set(foes))-current; newly_visible=incoming-set(foes)
            c['actual_following_position_under_visible_threat']+=bool(incoming)
            c['actual_gained_any_visible_threat_next']+=bool(incoming-current)
            c['previously_visible_foe_now_reaches_actor']+=bool(new_from_old)
            c['newly_revealed_foe_reaches_actor']+=bool(newly_visible)
            c['hp_shield_loss_next']+=health(nxt,a)<health(row,a)
            # Attribute geometric change to enemy movement at the observed next allied position.
            enemy_move=any(not can_reach(foes[e],mover) and can_reach(nxt['visible_enemies'][e],mover) for e in new_from_old)
            c['previously_visible_foe_moved_into_reach_holding_next_actor_position_fixed']+=enemy_move
            if all(e not in incoming for e in current) and incoming:c['actual_threats_entirely_new']+=1
    c['episodes']=1;c['episodes_with_follow']=bool(seen)
    return c,issues


def horizon(rows, i, actor, target):
    # Following four decision intervals t+1..t+4 require an observation at t+5 for fire confirmation.
    result=dict(ready_any=False, fired_any=False, fired_original=False, targeted=False,
                exposed=False, first_shot_step=None, shots=0)
    for j in range(i+1,i+5):
        row=rows[j]
        if actor not in row['allies']: continue
        ready=row['allies'][actor][4]<=8 and any(option(row,actor,e) for e in row['visible_enemies'])
        result['ready_any'] |= bool(ready)
        result['exposed'] |= bool(public_threats(row,actor))
        act=b.action(row,actor); aidx=b.number(actor)
        if act>=6 and row['native'][aidx]=='accepted':
            result['targeted']=True
            if fired(row,rows[j+1],actor):
                result['fired_any']=True; result['shots']+=1
                result['fired_original'] |= act==6+b.number(target)
                if result['first_shot_step'] is None: result['first_shot_step']=j-i
    result['hp4']=health(rows[i+4],actor)
    return result


def tally_pair(c, old, new, metric):
    c[metric+'_advance']+=bool(old[metric]);c[metric+'_follow']+=bool(new[metric]);
    c[metric+'_gained']+=not old[metric] and bool(new[metric]);c[metric+'_lost']+=bool(old[metric]) and not new[metric]


def audit(splits,limit=None):
    counts_by={a:Counter() for a in ('advance','follow_step')}; pair=Counter(); results=Counter(); bysplit={}; individual=[]; issues=[]
    for split in splits:
        manifest=json.loads((b.EVAL/'manifests'/(split+'.json')).read_text()); block=Counter(); split_stats=Counter();before=Counter();after=Counter()
        for index in range(1,min(len(manifest['episodes']),limit or 999)+1):
            ep,rows=b.read_game(split,'follow_step',index); old,base=b.read_game(split,'advance',index)
            assert ep['initial_state_sha256']==old['initial_state_sha256'] and ep['sc2_seed']==old['sc2_seed']
            for arm,rows_for_arm,stats in [('advance',base,before),('follow_step',rows,after)]:
                c,bad=counts(rows_for_arm,arm=='follow_step');counts_by[arm].update(c);stats.update(c)
                issues.extend([[split,index,ep['sc2_seed'],v] for v in bad])
            split_stats['episodes']+=1; split_stats['wins_advance']+=old['outcome']=='win';split_stats['wins_follow']+=ep['outcome']=='win'
            split_stats['gained']+=old['outcome']!='win' and ep['outcome']=='win';split_stats['lost']+=old['outcome']=='win' and ep['outcome']!='win'
            i=compare_prefix(base,rows)
            if i is None:continue
            row=rows[i];t=row['tactic']; w=t['visible_evidence']['unit_orders']
            assert t['advance_orders']==base[i]['actions']
            changed=[a for a in row['allies'] if b.action(row,a)!=b.action(base[i],a)]
            assert all(w[a]['intent']=='follow_step' for a in changed)
            split_stats['same_prefix_first_follow_games']+=1
            if i+5>=min(len(rows),len(base)):
                block['four_following_decisions_censored_games']+=1;continue
            block['four_following_decisions_complete_games']+=1; markers=[]
            for a in changed:
                left=horizon(base,i,a,w[a]['target']);right=horizon(rows,i,a,w[a]['target']);markers.append((left,right))
                block['first_follow_actor_pairs']+=1
                for m in ('ready_any','fired_any','fired_original','exposed'):tally_pair(block,left,right,m)
                block['total_shots_advance']+=left['shots'];block['total_shots_follow']+=right['shots']
                block['more_own_hp4']+=right['hp4']>left['hp4'];block['less_own_hp4']+=right['hp4']<left['hp4']
                individual.append(dict(split=split,seed=ep['sc2_seed'],step=row['step'],actor=a,old_outcome=old['outcome'],new_outcome=ep['outcome'],
                    target=w[a]['target'],prior_current_threats=w[a]['follow_step']['previous_threats'],step_move=b.action(row,a),advance_four=left,follow_four=right))
            old_any={'game_fired_any':any(x['fired_any'] for x,y in markers), 'game_ready_any':any(x['ready_any'] for x,y in markers)}
            new_any={'game_fired_any':any(y['fired_any'] for x,y in markers), 'game_ready_any':any(y['ready_any'] for x,y in markers)}
            for m in old_any:tally_pair(block,old_any,new_any,m)
        pair.update(block);results.update(split_stats);bysplit[split]=dict(wins=split_stats,first=block,advance=before,follow_step=after)
    examples=[]
    for fav in (True,False):
        pool=[x for x in individual if x['follow_four']['fired_any']==fav and x['advance_four']['fired_any']!=fav]
        if pool:examples.append(pool[0]);
    return dict(splits=splits,contract_passed=not issues and counts_by['follow_step']['actually_moved_in_chosen_direction']>0 and pair['fired_any_follow']>0,
        counts=counts_by, matched_opening_results=results, first_changed_prefix_four_steps=pair, by_split=bysplit,
        violations=issues[:30],violation_count=len(issues),examples=examples,
        definitions={'scope':'Every native decision compares actual orders against the shadow vector from advance on the same observation, including after the first divergence. Modified units must be ranged, stopped, out of legal physical fire range on all visible targets, and advance toward their assigned foe without adding any previously visible incoming weapon envelope. Existing exposure may persist.',
        'first':'First action divergence of each seed requires identical native state/masks at every shared prefix step and identical advance shadow actions. Track the same modified ranged units on both branches. Ready at any subsequent decision t+1..t+4 means able to submit an in-range attack and weapon cooldown <=8; confirmed fire requires an accepted target attack with CD above decay on next frame. Five subsequent observations required for equal follow-up; deaths give zero while dead. Later policy interventions within those four steps are included, so this is a branch comparison, not one forced action and a shared continuation.',
        'unit':'One actor-frame per changed unit on one decision. Game counts pool simultaneous changed actors. Observed geometric threat means at least one currently visible enemy can physically reach the unit; firing/damage from a specific enemy is unobservable.'})


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('splits',nargs='+');p.add_argument('--limit',type=int);p.add_argument('--out');args=p.parse_args();report=audit(args.splits,args.limit)
    if args.out:(HERE/args.out).write_text(json.dumps(report,indent=2,ensure_ascii=False)+'\n')
    print(json.dumps([report['contract_passed'],report['counts']['follow_step'],report['first_changed_prefix_four_steps'],report['violations'][:2]]))
