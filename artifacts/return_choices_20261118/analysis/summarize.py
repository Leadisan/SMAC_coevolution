"""Audit matched branch outcomes, cluster by independent complete game, and produce GLM evidence."""
import argparse
from collections import Counter, defaultdict
import hashlib
import json
from pathlib import Path
import random
import statistics

from menu import ACTIONS, PREDICATES, matches

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
WIN = 'win'
HP_THRESHOLD = .05
TOL = 1e-9

def dump(path, obj):
    path.write_text(json.dumps(obj, indent=2, ensure_ascii=False, allow_nan=False)+'\n')

def read(path):
    return json.loads(path.read_text())

def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()

def mean(xs):
    return statistics.fmean(xs) if xs else None

def scenerate(values):
    if not values:
        return None
    rng = random.Random(24995)
    boot = sorted(statistics.fmean(rng.choices(values, k=len(values))) for _ in range(4000))
    return dict(estimate=round(statistics.fmean(values),6), per_scene_bootstrap95=[round(boot[99],6),round(boot[3899],6)])

def delta(r, key):
    return r['candidate'][key] - r['reference'][key]

def wins(r):
    return int(r['candidate']['outcome']==WIN)-int(r['reference']['outcome']==WIN)

def signed(v, minimum):
    if v is None:
        return None
    if v >= minimum-TOL:
        return 1
    if v <= -minimum+TOL:
        return -1
    return 0

def trial_stats(rows):
    values=defaultdict(list)
    identical_count=0
    for r in rows:
        a,b = r['candidate'],r['reference']
        values['win'].append(wins(r))
        values['owner_hp'].append(delta(r,'owner_hp_ratio_t4'))
        values['owner_survival'].append(int(a['owner_alive_t4'])-int(b['owner_alive_t4']))
        values['ally_hp'].append(delta(r,'team_hp_ratio_t4'))
        values['enemy_hp'].append(delta(r,'enemy_team_hp_ratio_t4'))
        identical_count+=r['identical_full_actions']
    ww,hh = Counter(values['win']),Counter(signed(v,HP_THRESHOLD) for v in values['owner_hp'])
    surv=Counter(values['owner_survival'])
    return dict(available_calls=len(rows),same_fork_action=sum(r['reference']['action_at_fork']==r['candidate']['action_at_fork'] for r in rows),
        identical_full_actions=identical_count,terminal_call_gains=ww[1],terminal_call_losses=ww[-1],terminal_call_ties=ww[0],
        local_ownerhp_gain5=hh[1],local_ownerhp_loss5=hh[-1],local_ownerhp_other=hh[0],
        owner_survival_gain=surv[1],owner_survival_loss=surv[-1],
        win_delta=mean(values['win']),ownerhp_delta=mean(values['owner_hp']),teamhp_delta=mean(values['ally_hp']),enemyhp_delta=mean(values['enemy_hp']))

def collapse(rows, unavailable, all_scenes):
    group=defaultdict(list)
    for r in rows:
        group[r['scene']].append(r)
    by_scene={scene:trial_stats(events) for scene,events in sorted(group.items())}
    stats=trial_stats(rows)
    for key in ('win_delta','ownerhp_delta','teamhp_delta','enemyhp_delta'):
        stats.pop(key)
    values=[g['win_delta'] for g in by_scene.values()]
    health=[g['ownerhp_delta'] for g in by_scene.values()]
    stats.update(unavailable_calls=len(unavailable), distinct_scenes=len(by_scene), no_eligible_scenes=sorted(set(all_scenes)-by_scene.keys()),
                 win_gain_scenes=[s for s,g in by_scene.items() if g['win_delta']>0],
                 win_loss_scenes=[s for s,g in by_scene.items() if g['win_delta']<0],
                 ownerhp_gain5_scenes=[s for s,g in by_scene.items() if signed(g['ownerhp_delta'],HP_THRESHOLD)==1],
                 ownerhp_loss5_scenes=[s for s,g in by_scene.items() if signed(g['ownerhp_delta'],HP_THRESHOLD)==-1],
                 scene_mean_win_delta=scenerate(values),scene_mean_ownerhp_delta=scenerate(health),
                 scene_mean_teamhp_delta=mean([g['teamhp_delta'] for g in by_scene.values()]),
                 scene_mean_enemyhp_delta=mean([g['enemyhp_delta'] for g in by_scene.values()]))
    terminal=len(stats['win_gain_scenes'])>=2 and not stats['win_loss_scenes']
    local=len(stats['ownerhp_gain5_scenes'])>=2 and not stats['ownerhp_loss5_scenes'] and not stats['win_loss_scenes']
    tag = 'terminal_and_local' if terminal and local else 'terminal' if terminal else 'local' if local else None
    return stats,by_scene,tag

def flat_summary(end):
    result=dict(action=end['action_at_fork'],outcome=end['outcome'],local_steps=end['local_steps'],
        owner_hp4=round(end['owner_hp_ratio_t4'],4),owner_alive4=end['owner_alive_t4'],
        ally_team_hp4=round(end['team_hp_ratio_t4'],4),enemy_team_hp4=round(end['enemy_team_hp_ratio_t4'],4))
    for key in ('bound_hp_ratio_t4','alternate_target_hp_ratio_t4','bound_target_alive_t4','alternate_target_alive_t4','action_sequence_t4','submission','owner_cd_after','cooldown_reset_at_fork','option_end_at_fork'):
        if key in end:
            val=end[key]
            result[key]=round(val,4) if isinstance(val,float) else val
    return result

def make_example(row, reason):
    a=row['anchor']
    fields=['owner_cd','owner_hp_ratio','exposure','rule_action','alternate_action','legal_attacks','bound_hp_ratio','elapsed','ally_bound_attackers']
    return dict(example_id=f"{row['scene']:02d}-{row['step']:03d}-{row['action']}",reason=reason,scene=row['scene'],step=row['step'],
        invocation=a['invocation'],owner=a['owner'],target=a['target'],action=row['action'],
        pre={k:a[k] for k in fields if k in a},
        immediate=flat_summary(row['reference']), branch=flat_summary(row['candidate']) if row['available'] else None,
        same_fork_action=(row['candidate']['action_at_fork']==row['reference']['action_at_fork']) if row['available'] else None,
        identical_full_actions=row.get('identical_full_actions'))

def examples(rows):
    rows=sorted(rows,key=lambda k:(k['scene'],k['step'],ACTIONS.index(k['action'])))
    valid=[r for r in rows if r['available']]
    used=set()
    out=[]
    def pick(label, options):
        for r in options:
            uid=(r['scene'],r['step'],r['action'])
            if uid not in used:
                used.add(uid);out.append(make_example(r,label));return
    pick('局部保护原单位但终局失胜',[r for r in valid if delta(r,'owner_hp_ratio_t4')>=HP_THRESHOLD-TOL and wins(r)<0])
    for action in ACTIONS:
        pick(f'{action} 单次干预带来增胜',[r for r in valid if r['action']==action and wins(r)>0])
        pick(f'{action} 单次干预导致失胜',[r for r in valid if r['action']==action and wins(r)<0])
        pick(f'{action} 局部血盾上升而终局持平',[r for r in valid if r['action']==action and delta(r,'owner_hp_ratio_t4')>=HP_THRESHOLD-TOL and wins(r)==0])
        pick(f'{action} 局部血盾下降而终局持平',[r for r in valid if r['action']==action and delta(r,'owner_hp_ratio_t4')<=-HP_THRESHOLD+TOL and wins(r)==0])
    pick('首步指令相同且整局动作完全相同',[r for r in valid if r['identical_full_actions']])
    pick('有关动作分岔但局部和终局持平',[r for r in valid if not r['identical_full_actions'] and abs(delta(r,'owner_hp_ratio_t4'))<HP_THRESHOLD-TOL and wins(r)==0])
    pick('缺少可执行替代目标',[r for r in rows if not r['available']])
    return out

def compact_metrics(a):
    return {k:a[k] for k in ('available_calls','unavailable_calls','distinct_scenes','same_fork_action','identical_full_actions',
                   'terminal_call_gains','terminal_call_losses','terminal_call_ties',
                   'win_gain_scenes','win_loss_scenes','local_ownerhp_gain5','local_ownerhp_loss5','ownerhp_gain5_scenes','ownerhp_loss5_scenes')}

def analyze(split):
    data=ROOT/'native'/split
    pairs_path=data/'pairs.jsonl'
    anchors=read(data/'anchors.json')
    anchors={(a['scene'],a['step']):a for a in anchors}
    pairs=[json.loads(line) for line in pairs_path.read_text().splitlines()]
    assert len(pairs)==len(anchors)*len(ACTIONS)
    assert len({(r['scene'],r['step'],r['action']) for r in pairs})==len(pairs)
    from verify_pairs import audit, scene_ids
    overview, per_pair = audit(split,anchors,pairs)
    dump(HERE/f'{split}_verification.json',overview)
    scenes=scene_ids(split)
    for r in pairs:
        r['anchor']=anchors[r['scene'],r['step']]
        r.update(per_pair[r['scene'],r['step'],r['action']])
    all_stats={};detail={};candidate=[];distinct={}
    for action in ACTIONS:
        allowed=[r for r in pairs if r['action']==action]
        for pred in PREDICATES:
            ns=[r for r in allowed if matches(pred,r['anchor'])]
            good=[r for r in ns if r['available']]
            totals,by_scene,tag=collapse(good,[r for r in ns if not r['available']],scenes)
            key=action+'__'+pred
            signature=(action,tuple(sorted((r['scene'],r['step']) for r in good)))
            equivalent=distinct.get(signature)
            distinct.setdefault(signature,key)
            all_stats[key]=dict(support=tag,metrics=compact_metrics(totals),same_discovery_opportunities_as=equivalent)
            detail[key]=dict(metrics=totals,scenes=by_scene)
            if tag:
                candidate.append(dict(action=action,predicate=pred,support=tag,metrics=compact_metrics(totals),same_opportunities_as=equivalent))
    out=dict(split=split,scenes=scenes,anchors=len(anchors),
             no_opportunity_scenes=sorted(set(scenes)-{s for s,t in anchors}),
             actions={action:all_stats[action+'__always']['metrics'] for action in ACTIONS},
             candidates=candidate,conditions=all_stats,examples=examples(pairs),source_sha256=sha(pairs_path))
    dump(HERE/f'{split}_full.json',detail)
    dump(HERE/f'{split}_cards.json',out)
    print(split,'anchors',len(anchors),'candidates',[(c['action'],c['predicate'],c['support']) for c in candidate])

if __name__=='__main__':
    ap=argparse.ArgumentParser()
    ap.add_argument('split',choices=['discovery','validation'])
    analyze(ap.parse_args().split)
