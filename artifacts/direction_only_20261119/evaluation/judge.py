"""Replay-integrity, movement-contract and prospective paired scene audits."""
from collections import Counter, defaultdict
import gzip
import json
import sys

import numpy as np
from layout import HERE, ROOT, SEEDS, BASELINES, arms, checkpoint, game_path, lock_path, now, read, run, scene_manifest, sha, write

METRICS={'win':('wins','games'),'joint':('joint','opps'),'actual':('actual','opps'),'death':('dead','opps'),'loss':('loss','opps'),'known':('known','opps'),'return':('explicit','opps'),'multi_joint':('multi_joint','multi'),'multi_actual':('multi_actual','multi'),'multi_death':('multi_dead','multi'),'multi_loss':('multi_loss','multi')}


def score_window(rows,idx):
    r=rows[idx]; owner=r['owner']; target=r['target']; route=r['route']; later=[]
    for x in rows[idx+1:idx+4]:
        if x['owner']!=owner or x['invocation']!=r['invocation']: break
        if x['return_eligible']: later.append(x)
    submitted=[x for x in later if x['owner_action']==target+6 and x['native_submissions'][owner]=='accepted']
    explicit=any(x['bound_attack_reset'] for x in submitted)
    actual=bool(route['move_accepted'] and route['displaced'] is True and route['same_roster_observed_lower'] is True)
    hp_end=rows[min(idx+3,len(rows)-1)]['ally_hp_after'][owner]; hp0=r['owner_hp_before']; known=route['same_roster_observed_lower'] is not None
    return dict(action=r['owner_action'], step=r['step'], owner=owner, target=target, lower=route['lower_moves'], start_coverage=route['standing_exposure'], observed_coverage=route['same_roster_observed_exposure'], predicted={a:route['projected_exposure'][str(a)] for a in route['lower_moves']},margin={a:r['route_target_margin'].get(str(a)) for a in route['lower_moves']},
                actual=actual, known=known, joint=actual and explicit, had_return=bool(later),submitted=bool(submitted),explicit=explicit,
                end_reason=next((x['option_end'] for x in rows[idx:idx+4] if x['invocation']==r['invocation'] and x['option_end']),None),
                dead=hp_end<=0,loss=max(0.,hp0-hp_end),hp_start=hp0,hp_four=hp_end)


def per_game(round_id, split, arm, i, ep):
    loc=game_path(round_id,split,arm,i); receipt=read(loc/'completed.json'); where=loc/f"attempt-{receipt['attempt']}"
    assert sha(where/'result.json')==receipt['result_sha256']; result=read(where/'result.json'); episode=result['episode']; exit_code=read(where/'exit.json'); assert exit_code['code']==0
    assert (result['arm'],result['split'],result['scene'])==(arm,split,i)
    assert sha(lock_path(round_id,arm))==result['lock_sha256'] and sha(checkpoint(round_id,arm))==result['policy_sha256']
    assert sha(scene_manifest(split))==result['manifest_sha256'] and sha(where/'trajectory.jsonl.gz')==result['trajectory_sha256']
    assert sha(where/'episode.SC2Replay')==episode['replay_sha256']==result['archive']['replay_sha256']
    assert episode['complete'] and (episode['sc2_seed'],episode['scenario_sha256'])==(ep['sc2_seed'],ep['sha256'])
    if split!='development': assert read(HERE/'releases'/f'{split}.json')['utc']<=exit_code['started']
    with gzip.open(where/'trajectory.jsonl.gz','rt') as f: rows=[json.loads(l) for l in f]
    assert len(rows)==episode['steps'] and rows[-1]['terminated']
    counters=Counter(games=1,wins=int(episode['outcome']=='win'),steps=len(rows))
    calls=defaultdict(list)
    for idx,r in enumerate(rows):
        assert r['step']==idx+1 and r['observation_errors']==0 and all(mask[a] for mask,a in zip(r['masks'],r['actions']))
        owner=r['owner']
        if owner is None:
            assert r['actions']==r['base_actions'] and not r['route_eligible'];continue
        assert all(a==b for j,(a,b) in enumerate(zip(r['actions'],r['base_actions'])) if j!=owner)
        assert r['actions'][owner]==r['owner_action'] and r['native_submissions'][owner]=='accepted'
        calls[r['invocation']].append((idx,r))
    for pairs in calls.values():
        g=[rr for _,rr in pairs]; assert 1<=len(g)<=4 and g[0]['started'] and g[0]['owner_hp_before']<=.8 and g[-1]['option_end']
        assert len({(r['owner_tag'],r['owner'],r['target']) for r in g})==1
        moved=False
        for r in g:
            q=r['route']; d=r['owner_action']; mask=r['masks'][r['owner']]; lower=q['lower_moves'] if q else []
            gate=not moved and r['owner_cd']>8 and bool(lower); multi=gate and len(lower)>1
            returning=moved and r['owner_cd']<=8 and bool(mask[r['target']+6]); assert returning==r['return_eligible'] and (not returning or d==r['target']+6)
            assert r['phase_prior_accepted_move']==moved and gate==r['route_eligible'] and multi==r['trainable_competition']
            if gate and arm!='parent':
                values=q['projected_exposure']; min_cov=min(values[str(a)] for a in lower); tied=[a for a in lower if values[str(a)]==min_cov]; margins=r['route_target_margin']; valid=[a for a in tied if margins[str(a)] is not None and margins[str(a)]>=0]
                strong=r['route_rule_choice']; assert strong in tied and (not all(margins[str(a)] is not None for a in tied) or not valid or strong in valid)
                if arm=='strong': assert d==strong
            ref=r['route_rule_choice'] if gate and arm!='parent' else r['owner_reference_action']
            if arm not in BASELINES:
                assert ref==r['movement_reference_action'] and (2<=ref<=5)==(2<=d<=5)
                assert r['direction_gate']==multi and r['direction_changed']==(d!=ref)
                if multi:
                    assert sorted(r['direction_allowed'])==sorted(lower) and d in lower
                    counters['multi_choices']+=1; counters['multi_action_changes']+=(d!=ref)
                else: assert d==ref
            else: assert d==ref
            moved=moved or bool(q and q['move_accepted'])
        sample=next((idx for idx,r in pairs if r['route_eligible']),None)
        if sample is None: continue
        w=score_window(rows,sample); multi=len(w['lower'])>=2
        counters.update(opps=1,joint=w['joint'],actual=w['actual'],known=w['known'],known_zero=not w['known'],dead=w['dead'],loss=w['loss'],explicit=w['explicit'],had_return=w['had_return'],submitted=w['submitted'],joint_alive=w['joint'] and not w['dead'],multi=multi)
        if multi: counters.update(multi_joint=w['joint'],multi_actual=w['actual'],multi_dead=w['dead'],multi_loss=w['loss'])
    counters.update(calls=len(calls),no_opportunity_games=not counters['opps'])
    return rows, counters, episode['initial_state_sha256']


def first_divergence(base, other, directional):
    keys=('before_sha256','manager_sha256','masks','base_actions','owner','target','invocation','elapsed','parent_hidden_before_sha256','parent_hidden_after_sha256','route_eligible','return_eligible','owner_reference_action','route_target_margin')
    for idx,(x,y) in enumerate(zip(base,other)):
        assert all(x.get(k)==y.get(k) for k in keys),(idx,[k for k in keys if x.get(k)!=y.get(k)])
        if x['actions']!=y['actions']:
            assert x['route_eligible'] and all(a==b for j,(a,b) in enumerate(zip(x['actions'],y['actions'])) if j!=x['owner'])
            if directional: assert y['direction_gate'] and x['owner_action']==y['movement_reference_action'] and x['owner_action'] in y['direction_allowed'] and y['owner_action'] in y['direction_allowed']
            return dict(base=score_window(base,idx), candidate=score_window(other,idx), step=idx+1, before=x['before_sha256'])
    assert len(base)==len(other)
    return None


def total(values):
    c=Counter()
    for x in values: c.update(x)
    return c


def rate(a,n,d):
    return a[n]/a[d] if a[d] else None


def describe(arms_by_scene):
    n=len(next(iter(arms_by_scene.values())))
    cards={}
    groups={k:[a for a in arms_by_scene if a.split('_')[0]==k] for k in ('parent','strong','revised','control')};groups={k:v for k,v in groups.items() if v}
    for key,group in groups.items():
        by_seed={a:total(arms_by_scene[a].values()) for a in group}; pooled=total(by_seed.values()); cards[key]=dict(per_seed=by_seed,total=pooled,rates={m:rate(pooled,*f) for m,f in METRICS.items()},wins=[v['wins'] for v in by_seed.values()])
    return cards,groups


def compare(raw,groups,alpha):
    n=len(next(iter(raw.values()))); reps=max(40000,int(30/alpha)); reps=min(reps,300000)
    # Multinomial frequencies are sequence-bootstrap resamples of the independent whole scenes.
    rng=np.random.default_rng(783194)
    metric_keys=sorted({s for f in METRICS.values() for s in f}); cols={key:i for i,key in enumerate(metric_keys)}
    matrices={name:np.array([[sum(raw[a][scene][k] for a in group) for k in metric_keys] for scene in range(1,n+1)]) for name,group in groups.items()}
    comp=[('revised','strong'),('revised','parent')]+([('revised','control'),('control','strong')] if 'control' in groups else [])
    estimates={}; distributions={}
    for lhs,rhs in comp:
        for key,(num,den) in METRICS.items():
            def calc(name):
                v=matrices[name].sum(axis=0);return v[cols[num]]/v[cols[den]] if v[cols[den]] else float('nan')
            estimates[lhs,rhs,key]=calc(lhs)-calc(rhs); distributions[lhs,rhs,key]=[]
    for start in range(0,reps,512):
        freq=rng.multinomial(n,np.full(n,1./n),size=min(512,reps-start)).astype(float)
        totals={k:freq @ m for k,m in matrices.items()}
        with np.errstate(divide='ignore',invalid='ignore'):
            for (lhs,rhs,key),dist in distributions.items():
                num,den=METRICS[key]; a,b=totals[lhs],totals[rhs];dist.append(a[:,cols[num]]/a[:,cols[den]]-b[:,cols[num]]/b[:,cols[den]])
    pairs={}
    for lhs,rhs in comp:
        group=pairs[f'{lhs}_minus_{rhs}']={}
        for key in METRICS:
            est=estimates[lhs,rhs,key]; v=np.concatenate(distributions[lhs,rhs,key]);v=v[np.isfinite(v)]
            group[key]=dict(diff=float(est) if np.isfinite(est) else None,ci95=np.quantile(v,[.025,.975]).tolist() if len(v) else None,one_sided_bounds=np.quantile(v,[alpha,1-alpha]).tolist() if len(v) else None,usable=len(v))
        flips=[]
        for i,a in enumerate(groups[lhs]):
            b=groups[rhs][i%len(groups[rhs])];ds=[raw[a][j]['wins']-raw[b][j]['wins'] for j in range(1,n+1)];flips.append(dict(arm=a,base=b,gains=ds.count(1),losses=ds.count(-1)))
        group['win_flips']=flips
    return pairs,reps


def report(round_id,split):
    m=read(scene_manifest(split)); raw=defaultdict(dict); diffs=defaultdict(dict); phase='development' if split=='development' else 'confirmation'
    alpha=.025 if phase=='development' else read(HERE/'releases'/f'{split}.json')['alpha']
    for i,ep in enumerate(m['episodes'], start=1):
        base,base_counters,state=per_game(round_id,split,'strong',i,ep);raw['strong'][i]=base_counters
        for a in arms(split):
            if a=='strong':continue
            rows,c,initial=per_game(round_id,split,a,i,ep); assert initial==state;raw[a][i]=c
            diff=first_divergence(base,rows,a not in BASELINES)
            if diff: diffs[a][i]=diff
    cards,groups=describe(raw); pairs,reps=compare(raw,groups,alpha)
    strong=pairs['revised_minus_strong']; parent=pairs['revised_minus_parent'];bounds='one_sided_bounds'
    def test(metric,idx,fn):return bool(metric[bounds] is not None and fn(metric[bounds][idx]))
    checks=dict(joint=test(strong['joint'],0,lambda d:d>0),actual=test(strong['actual'],0,lambda d:d>=-.05),death=test(strong['death'],1,lambda d:d<=.03),loss=test(strong['loss'],1,lambda d:d<=.03),win_parent=test(parent['win'],0,lambda d:d>0),win_strong=test(strong['win'],0,lambda d:d>0))
    measured={}
    for a,dat in diffs.items():
        c=Counter()
        for d in dat.values():
            x,y=d['base'],d['candidate'];c.update(gain=int(y['joint'] and not x['joint']),forget=int(x['joint'] and not y['joint']),both=int(x['joint'] and y['joint']),neither=int(not x['joint'] and not y['joint']))
        measured[a]=dict(c,branched=len(dat),same=len(m['episodes'])-len(dat))
    output=dict(round=int(round_id),split=split,utc=now(),scenes=len(m['episodes']),games=len(arms(split))*len(m['episodes']),uncertainty={'alpha':alpha,'resamples':reps},cards=cards,pairs=pairs,criteria=checks,local=all(checks[k] for k in ('joint','actual','death','loss')),admit=all(checks.values()),first_divergence=measured,notes='Development may be reused for diagnosis. First natural divergence has common prefix and other units matched; subsequent policy actions may diverge. Incidence denominators vary by policy.',models=sha(run(round_id)/'models.json'),manifest=sha(scene_manifest(split)))
    directory=run(round_id);write(directory/f'{split}_raw.json',dict(by_scene=raw,first_differences=diffs))
    write(directory/f'{split}_results.json',output)
    print(round_id,split,'games',output['games'], {k:(v['total']['joint'],v['total']['opps'],v['wins']) for k,v in cards.items()},checks)

if __name__=='__main__':report(*sys.argv[1:])
