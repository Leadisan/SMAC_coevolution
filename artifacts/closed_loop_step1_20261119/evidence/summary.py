"""Development-only first route opportunities and one-move controlled alternatives."""
from collections import Counter
import gzip
import hashlib
import json
from pathlib import Path

HERE=Path(__file__).resolve().parent
def sha(path):return hashlib.sha256(path.read_bytes()).hexdigest()
def read(path):return json.loads(path.read_text())
def rows(p):
    with gzip.open(p,'rt') as f:return [json.loads(l) for l in f]
def record(r,game):
    route=r['route']
    return dict(id=('D' if game['split']=='discovery' else 'V')+f"{game['scene']:02}.{r['step']}",
        owner=f"u{r['owner']}",target=f"e{r['target']}",invocation=r['invocation'],step=r['step'],
        cd=round(r['owner_cd'],2),initial_exposure=route['standing_exposure'],legal_moves=route['legal_moves'],
        projected_exposure=route['projected_exposure'],improving=route['lower_moves'],chosen=r['owner_action'],
        moved=route['move_accepted'],displacement=None if route['displacement'] is None else round(route['displacement'],3),
        observed_exposure=route['same_roster_observed_exposure'],effective_hp_after=round(r['owner_hp_after'],4),
        outcome=game['outcome'])

def summary():
    counters=Counter(); totals={}; scene_counts={}; rec=[]; pairs=[]; manifests={}
    for split in ('discovery','validation'):
        counts=Counter()
        for n in range(1,9 if split=='discovery' else 17):
            f=HERE/'games'/split/f'scene-{n:03}'
            base=f/'replay'
            game=read(base/'audit.json')
            assert sha(base/'routes.jsonl.gz')==game['route_sha256']
            data=rows(base/'routes.jsonl.gz')
            assert len(data)==game['verified_original_steps']==game['steps']
            manifests[split+str(n)]=game['source_trajectory_sha256']
            cs=Counter(games=1,decisions=len(data),wins=int(game['outcome']=='win'))
            cs['invocations']=len({r['invocation'] for r in data if r.get('owner') is not None})
            seen=set();first_absent=False
            for r in data:
                if r['route'] is None or r['phase_prior_accepted_move']:continue
                route=r['route']
                if route['has_lower_route'] is not True:
                    label='nonimproving' if route['has_lower_route'] is False else 'unknown'
                    cs[label+'_opportunity_decisions']+=1
                    if not first_absent:
                        rec.append(dict(kind=label,**record(r,game)));first_absent=True
                    continue
                cs['improving_decisions']+=1
                cs['improving_decisions_chosen']+=int(route['lower_move_accepted'])
                if r['invocation'] in seen:continue
                seen.add(r['invocation'])
                cs['first_opportunity']+=1
                correct=route['lower_move_accepted']
                k='chosen' if correct else 'missed'
                cs[k]+=1
                cs[k+'_physically_displaced']+=int(route['move_accepted'] and route['displaced'] is True)
                cs[k+'_observed_reduced']+=int(route['same_roster_observed_lower'] is True)
                cs[k+'_observed_known']+=int(route['same_roster_observed_lower'] is not None)
                rec.append(dict(kind=k,**record(r,game)))
            cs['scene_with_first_opportunity']=bool(cs['first_opportunity'])
            cs['scene_with_miss']=bool(cs['missed'])
            cs['scene_with_chosen']=bool(cs['chosen'])
            counts.update(cs)
            scene_counts[split+str(n)]=dict(cs)
            probe=f/'counterfactual'
            if not (probe/'audit.json').is_file():continue
            cf=read(probe/'audit.json')
            if 'skip' in cf:continue
            assert sha(probe/'routes.jsonl.gz')==cf['route_sha256']
            newdata=rows(probe/'routes.jsonl.gz')
            h=cf['verified_fork']['step']-1
            assert cf['verified_original_steps']==h
            def chain(data):
                win=[r for r in data[h:] if r['invocation']==data[h]['invocation']]
                return dict(at_fork=record(data[h],cf if data is newdata else game),
                            afterward_bound_ready=any(r.get('phase_eligible') for r in win[1:]),
                            afterward_bound_command_and_reset=any(r.get('phase_eligible') and r.get('bound_attack_reset') for r in win[1:]),
                            exit=win[-1]['option_end'])
            pairs.append(dict(split=split,scene=n,step=h+1,baseline=chain(data),alternative=chain(newdata)))
        totals[split]=dict(counts);counters.update(counts)
    output=dict(scope='historical development only; P1, guided v8 seed 172 plus immediate return on original bound target',total=dict(counters),
                by_split=totals,by_scene=scene_counts,per_opportunity=rec,source_traces=manifests)
    (HERE/'opportunities.json').write_text(json.dumps(output,indent=2)+'\n')
    first=lambda pred: next(i for i in rec if pred(i))
    selected=[first(lambda i:i['kind']=='missed' and i['id'].startswith('D02.')),first(lambda i:i['kind']=='missed' and i['id'].startswith('V') and i['observed_exposure'] is not None and i['observed_exposure']>=i['initial_exposure']),
        first(lambda i:i['kind']=='chosen' and i['observed_exposure'] is not None and i['observed_exposure']<i['initial_exposure']),
        first(lambda i:i['kind']=='chosen' and i['observed_exposure'] is not None and i['observed_exposure']>=i['initial_exposure']),
        first(lambda i:i['kind']=='nonimproving')]
    compact=dict(development_only=True,scenes=counters['games'],verified_joint_decisions=counters['decisions'],
        possible_calls=counters['first_opportunity'],chose_an_improving_direction=counters['chosen'],missed=counters['missed'],
        scenes_with_miss=counters['scene_with_miss'],selected=selected)
    (HERE/'baseline_card.json').write_text(json.dumps(compact,indent=2)+'\n')
    if len(pairs)==counters['scene_with_miss']:
        local=Counter(); eligible=Counter()
        for pair in pairs:
            base=pair['baseline']['at_fork'];alt=pair['alternative']['at_fork']
            b=base['observed_exposure'];a=alt['observed_exposure']
            k='unknown_endpoint' if a is None or b is None else 'safer_than_original' if a<b else 'worse_than_original' if a>b else 'equal_exposure'
            local[k]+=1
            local['moved_with_observed_displacement']+=bool(alt['moved'] and alt['displacement'] is not None and alt['displacement']>0)
            local['outcome_'+base['outcome']+'_to_'+alt['outcome']]+=1
            for arm in ('baseline','alternative'):
                eligible[arm+'_subsequent_bound_available']+=pair[arm]['afterward_bound_ready']
                eligible[arm+'_subsequent_bound_reset']+=pair[arm]['afterward_bound_command_and_reset']
        (HERE/'paired_probes.json').write_text(json.dumps(dict(scenes=len(pairs),local=local,return_chain=eligible,pairs=pairs),indent=2)+'\n')
    print('baseline',compact['possible_calls'],compact['missed'],compact['scenes_with_miss'], 'paired',len(pairs))

if __name__=='__main__':summary()
