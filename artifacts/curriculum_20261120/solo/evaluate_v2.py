"""Evaluate frozen endgame policy and the local game-mechanic intervention independently."""
from collections import Counter
from math import comb
from paired_outcome import compare,statistics,games
from run_solo import HERE,read,write,sha


def scope(rows):
    by_type=Counter(); actions=Counter()
    for g in rows:
        for w in g['windows']:
            if not w['obs']:continue
            obs=w['obs']
            by_type[obs['pair']]+=1
            actions[obs.get('decision','unknown')]+=1
    return dict(decisions_by_type=by_type,decisions_by_kind=actions)


def chance(gains,losses):
    k=gains+losses
    return min(1.0,2*sum(comb(k,i) for i in range(min(gains,losses)+1))/(2**k)) if k else 1.0


def inspect(stage):
    n={'confirm2':96,'target2':64,'extra':7}[stage]
    inputs={k:[games(stage,i,k) for i in range(n)] for k in ('baseline','v2')} if stage!='extra' else None
    idx=list(range(n)) if stage=='extra' else read(HERE/f'{stage}_special_opportunities.json')['eligible']
    valid=[];curated=[]
    by_cells={}
    if inputs:
        for b,c in zip(inputs['baseline'],inputs['v2']):
            item=compare(b,c,True);valid.append(item)
            if item['change']:by_cells.setdefault(item['change']['pair'],[]).append(item)
    results={}
    for mode in ('shoot','baseline'):
        comparisons=[compare(games(stage,i,mode),games(stage,i,'space3.5'),True) for i in idx]
        current=statistics(comparisons)
        current['exact_paired_p']=chance(current['gained'],current['lost'])
        current['next_shot_known_equal']=sum(bool(c) and c['base']['next_shot_delay'] is not None and
                   c['base']['next_shot_delay']==c['candidate']['next_shot_delay'] for r in comparisons if (c:=r['change']))
        current['qualified_true_duels']=[r['seed'] for r in comparisons if (c:=r['change']) and
            c['actual_living']==[1,1] and c['delta']['exchange']>=1 and c['base']['next_shot_delay'] is not None and
            c['candidate']['next_shot_delay'] is not None and c['candidate']['next_shot_delay']<=c['base']['next_shot_delay']]
        current['source_actual_alive_at_first_special_opportunity']={
            str(cases['seed']):next(x['actual_living'] for x in cases['windows'] if x['obs'] and x['obs']['pair']=='74-73')
            for i in idx for cases in (games(stage,i,'baseline'),)}
        current['pairs']=comparisons
        results[mode]=current
    if inputs:
        whole=statistics(valid);whole['exact_paired_p']=chance(whole['gained'],whole['lost'])
        eligible=[g for g in inputs['v2'] if any(w['obs'] for w in g['windows'])]
        entries=scope(eligible); entries['episodes_with_online_opportunity']=len(eligible)
        entries['episodes_with_own_learned_actions']=sum(any((w['obs'] or {}).get('decision') in ('attack','move','cooldown_move') for w in g['windows']) for g in eligible)
        entries['episodes_with_true_duel']=sum(any(w['obs'] and w['actual_living']==[1,1] for w in g['windows']) for g in eligible)
        shot_counts=Counter()
        for g,b in zip(inputs['v2'],inputs['baseline']):
            if not g['windows']:continue
            find=lambda game:next((r['t']-game['start'] for r in game['windows'] if r['shots'][0]),None)
            u,v=find(g),find(b)
            shot_counts['first_own_shot_timing_equal']+=int(u==v)
            shot_counts['candidate_first_shot_within_four_steps']+=int(u is not None and u<4)
        entries.update(shot_counts)
        return dict(n=n,whole_game=whole,coverage=entries,groups={k:statistics(v) for k,v in by_cells.items()},
                    specialty=results,pairs=valid)
    return dict(n=n,specialty=results)


if __name__=='__main__':
    values={stage:inspect(stage) for stage in ('extra','confirm2','target2')}
    write(HERE/'second_validation.json',values)
    combined=[values[stage] for stage in ('confirm2','target2')]
    enough=sum(len(x['specialty']['shoot']['qualified_true_duels']) for x in combined)>=2
    full_ok=all(x['whole_game']['after_wins']>=x['whole_game']['before_wins'] for x in combined)
    inside=all(stats['after_wins']>=stats['before_wins'] for x in combined for stats in x['specialty'].values())
    pilot=enough and full_ok and inside
    contact_ok=all(not any(r['win_delta']<0 and r['change']['pair']!='74-73' for r in x['pairs']) for x in combined)
    write(HERE/'admission.json',dict(pilot_specialty=pilot,pilot_supported_general_contact=contact_ok,
        enrolled='contact_v2.ContactV2' if pilot else None,deployment_default='split_muster unchanged',cohorts=['confirm2','target2'],
        sources={p:sha(HERE/p) for p in ('second_validation.json','admission_v2.json','revision_protocol.json',
                                         'special_frozen.json','contact_v2.py','learned_model.json')}))
    for stage,x in values.items():
        print(stage,x.get('whole_game',{}),{k:{m:v[m] for m in ('n','before_wins','after_wins','changed','improved4','worse4','qualified_true_duels')} for k,v in x['specialty'].items()},flush=True)
    print('pilot',pilot,'contact',contact_ok)
