"""Recompute first-opportunity outcomes from raw native trajectories and resample scenes in pairs."""
from collections import Counter, defaultdict
import gzip
import json
from pathlib import Path
import sys

import numpy as np

from prepare import BASELINES, HERE, KINDS, SEEDS, actor_seeds, arms, checkpoint, now, read, sha, write
from evaluate import folder_for

NUM = {'joint':'chain','actual':'actual','known':'known','return_legal':'return_legal','return_submit':'return_submit',
       'return_reset':'return_reset','death':'deaths','loss':'loss','choice':'chose','compete':'compete','safely_returned':'safe_at_t4_chain'}


def game(split, arm, scene, episode):
    loc = folder_for(split, arm, scene)
    receipt = read(loc/'completed.json')
    path = loc/f"attempt-{receipt['attempt']}"
    result = read(path/'result.json')
    data = result['episode']
    assert (result['arm'],result['split'],result['scene']) == (arm,split,scene)
    assert read(path/'exit.json')['code'] == 0 and sha(path/'result.json') == receipt['result_sha256']
    assert result['source_sha256'] == sha(HERE/'sources.json') and result['policy_sha256'] == sha(checkpoint(arm))
    assert result['manifest_sha256'] == sha(HERE/f'{split}_manifest.json')
    assert data['replay_sha256'] == result['archive']['replay_sha256'] == sha(path/'episode.SC2Replay')
    assert sha(path/'trajectory.jsonl.gz') == result['trajectory_sha256'] and data['complete']
    assert data['sc2_seed'] == episode['sc2_seed'] and data['scenario_sha256'] == episode['sha256']
    with gzip.open(path/'trajectory.jsonl.gz','rt') as stream:
        rows = [json.loads(line) for line in stream]
    assert len(rows) == data['steps'] and rows[-1]['terminated']
    groups = defaultdict(list)
    kind = arm.split('_')[0]
    for idx, r in enumerate(rows, start=1):
        assert r['step'] == idx and r['observation_errors'] == 0
        assert all(mask[a] for a,mask in zip(r['actions'],r['masks']))
        owner = r['owner']
        if owner is None:
            assert r['actions'] == r['base_actions'] and not r['route_eligible']
            continue
        assert all(a==b for j,(a,b) in enumerate(zip(r['actions'], r['base_actions'])) if j!=owner)
        assert r['owner_action'] == r['actions'][owner] and r['native_submissions'][owner] == 'accepted'
        groups[r['invocation']].append(r)
    c = Counter(games=1,wins=int(data['outcome']=='win'),calls=len(groups),steps=len(rows))
    for group in groups.values():
        assert 1 <= len(group) <= 4 and group[0]['started'] and group[0]['owner_hp_before'] <= .8
        assert len({(r['owner_tag'],r['owner'],r['target']) for r in group})==1 and group[-1]['option_end']
        moved = False
        for r in group:
            owner, target = r['owner'], r['target']
            msg = r['route']
            gate = not moved and r['owner_cd'] > 8 and bool(msg and msg['lower_moves'])
            compete = gate and len(msg['lower_moves']) >= 2
            ret = moved and r['owner_cd']<=8 and bool(r['masks'][owner][6+target])
            assert moved == r['phase_prior_accepted_move'] and gate == r['route_eligible'] and compete == r['trainable_competition']
            assert ret == r['return_eligible'] and (not ret or r['owner_action'] == 6+target)
            if not gate or kind == 'parent':
                assert r['owner_reference_action'] == r['owner_action']
            if gate and kind in ('human','strong'):
                margin = r['route_target_margin']
                exposure = msg['projected_exposure']
                m = min(exposure[str(a)] for a in msg['lower_moves'])
                tied = [a for a in msg['lower_moves'] if exposure[str(a)]==m]
                assert r['owner_action'] in tied and r['owner_action']==r['route_rule_choice']
                if kind=='strong' and all(margin[str(a)] is not None for a in tied) and any(margin[str(a)]>=0 for a in tied):
                    assert margin[str(r['owner_action'])]>=0
            if gate and kind in ('control','revised') and not compete:
                assert r['owner_action'] == r['route_rule_choice']
            moved = moved or bool(msg and msg['move_accepted'])
        first = next((r for r in group if r['route_eligible']),None)
        if first is None:
            continue
        route = first['route']
        obs = route['same_roster_observed_lower']
        actual = route['move_accepted'] and route['displaced'] is True and obs is True
        later = [r for r in group if r['step'] > first['step'] and r['return_eligible']]
        submit = [r for r in later if r['owner_action']==first['target']+6 and r['native_submissions'][first['owner']]=='accepted']
        reset = any(r['bound_attack_reset'] for r in submit)
        endpoint = rows[min(len(rows),first['step']+3)-1]['ally_hp_after'][first['owner']]
        c.update(opps=1, compete=first['trainable_competition'], chose=route['lower_move_accepted'],
                 displacement=route['displaced'] is True and route['move_accepted'], known=obs is not None, unknown=obs is None,
                 actual=actual, chain=actual and reset, safe_at_t4_chain=actual and reset and endpoint>0,
                 return_legal=bool(later),return_submit=bool(submit),return_reset=reset, return_after_actual=actual and bool(later),
                 deaths=endpoint<=0,loss=max(0.,first['owner_hp_before']-endpoint), short_terminal=first['step']+3>len(rows))
    c['no_call_games'] = not bool(groups)
    c['no_opp_games'] = not bool(c['opps'])
    return rows, c, data['initial_state_sha256']


def paired_prefix(base, candidate):
    keys = ('before_sha256','manager_sha256','base_actions','masks','owner','target','invocation','elapsed','parent_hidden_before_sha256','parent_hidden_after_sha256','owner_reference_action','route_eligible','return_eligible','route_target_margin','owner_position')
    for a,b in zip(base,candidate):
        assert all(a.get(k)==b.get(k) for k in keys), (a['step'],[k for k in keys if a.get(k)!=b.get(k)])
        if a['actions']!=b['actions']:
            assert a['route_eligible'] and all(x==y for j,(x,y) in enumerate(zip(a['actions'],b['actions'])) if j!=a['owner'])
            return dict(step=a['step'], owner=a['owner'], target=a['target'], base=a['owner_action'], candidate=b['owner_action'])
    assert len(base)==len(candidate)
    return None


def combined(values):
    out=Counter()
    for c in values:
        out.update(c)
    return out


def summary(split, kinds):
    scenarios=read(HERE/f'{split}_manifest.json')['episodes']
    records=defaultdict(dict)
    receipts=[]
    for scene, ep in enumerate(scenarios, start=1):
        reference=None
        init=None
        for arm in arms(kinds):
            rows, c, state=game(split,arm,scene,ep)
            records[arm][scene]=c
            if reference is None:
                assert arm=='parent_172'
                reference, init = rows, state
            else:
                assert state==init
                receipts.append(dict(arm=arm,scene=scene,first_divergent_step=paired_prefix(reference,rows)))
    return records, receipts


def cards(records, kinds):
    result={}
    for kind in kinds:
        per_seed={str(s):combined(records[f'{kind}_{s}'].values()) for s in actor_seeds(kind)}
        tot=combined(per_seed.values())
        rate={name: (tot[k]/tot['opps'] if tot['opps'] else None) for name,k in NUM.items()}
        result[kind]={'seeds':per_seed,'total':tot,'rates':rate,'wins':[c['wins'] for c in per_seed.values()]}
    return result


def pairs(records, reference):
    n=len(records['parent_172'])
    draw=np.random.default_rng(198713).integers(0,n,size=(20000,n))
    def per_scene(kind, num, den):
        common = [records[f'{kind}_{s}'] for s in actor_seeds(kind)]
        return np.asarray([[sum(r[i][k] for r in common) for i in range(1,n+1)] for k in (num,den)],float)
    def paired_ratio(kind,other,num,den):
        def rat(k):
            a,b=per_scene(k,num,den)
            with np.errstate(divide='ignore',invalid='ignore'):
                return (a.sum()/b.sum(), a[draw].sum(axis=1)/b[draw].sum(axis=1))
        a,ab=rat(kind); b,bb=rat(other)
        vals=ab-bb
        ok=vals[np.isfinite(vals)]
        return {'diff':float(a-b) if np.isfinite(a-b) else None, 'ci95':np.quantile(ok,[.025,.975]).tolist() if len(ok) else None, 'usable_resamples':len(ok)}
    comparisons=[('revised','parent'),('revised','control'),('revised','human'),('revised','strong'),('strong','human'),('control',reference)]
    out={}
    for kind,other in comparisons:
        result={'win':paired_ratio(kind,other,'wins','games')}
        for name,key in NUM.items():
            result[name]=paired_ratio(kind,other,key,'opps')
        flip=[]
        for s in actor_seeds(kind):
            bseed=s if other not in BASELINES else 172
            d=[records[f'{kind}_{s}'][i]['wins']-records[f'{other}_{bseed}'][i]['wins'] for i in range(1,n+1)]
            flip.append({'seed':s,'gained':d.count(1),'lost':d.count(-1),'both_same':d.count(0)})
        result['paired_win_flips']=flip
        out[f'{kind}_minus_{other}']=result
    return out


def select():
    records, _=summary('development',BASELINES)
    stats=cards(records,BASELINES)
    def key(name):
        rate=stats[name]['rates']
        return (rate['joint'] if rate['joint'] is not None else -1,rate['actual'] if rate['actual'] is not None else -1,name=='human')
    chosen=max(('human','strong'),key=key)
    write(HERE/'selected_rule.json',dict(utc=now(),selected=chosen,cards=stats,rule='joint, actual, then human; development only',n=len(records['parent_172']),manifest_sha256=sha(HERE/'development_manifest.json')))
    print('development selected',chosen)


def report(split):
    selected=read(HERE/'selected_rule.json')['selected']
    records, certificates=summary(split,KINDS)
    table=cards(records,KINDS)
    delta=pairs(records,selected)
    versus=delta[f'revised_minus_{selected}']
    threshold=read(HERE/'protocol.json')['gates']
    def passes(pair, key, idx, compare):
        interval=pair[key]['ci95']
        return bool(interval and compare(interval[idx]))
    tested={
        'joint':passes(versus,'joint',0,lambda x:x>threshold['joint_minus_selected_rule_lower95_must_exceed']),
        'actual':passes(versus,'actual',0,lambda x:x>=threshold['actual_lower_minus_selected_rule_lower95_min']),
        'death':passes(versus,'death',1,lambda x:x<=threshold['deaths_minus_selected_rule_upper95_max']),
        'hp_loss':passes(versus,'loss',1,lambda x:x<=threshold['loss_minus_selected_rule_upper95_max']),
        'win_parent':passes(delta['revised_minus_parent'],'win',0,lambda x:x>threshold['win_minus_parent_and_selected_rule_lower95_must_exceed']),
        'win_rule':passes(versus,'win',0,lambda x:x>threshold['win_minus_parent_and_selected_rule_lower95_must_exceed'])}
    result=dict(split=split, selected_manual=selected, scenes=len(records['parent_172']), games=sum(len(v) for v in records.values()), total_steps=sum(c['steps'] for arm in records.values() for c in arm.values()), cards=table, pairs=delta,
                criteria=tested,local_competence=all(tested[k] for k in ('joint','actual','death','hp_loss')),admission=all(tested.values()))
    write(HERE/f'{split}_audit.json',dict(by_arm_scene=records,prefix_vs_parent=certificates,manifest_sha256=sha(HERE/f'{split}_manifest.json'),models=sha(HERE/'final_models.json'),sources=sha(HERE/'sources.json')))
    write(HERE/f'{split}_results.json',result)
    print(split,result['games'],{k:(v['wins'],v['total']['chain'],v['total']['opps']) for k,v in table.items()},tested)

if __name__=='__main__':
    if sys.argv[1]=='select': select()
    else: report(sys.argv[1])
