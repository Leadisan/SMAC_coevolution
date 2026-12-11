"""Count realized fallback by two distinct development denominators."""
from collections import Counter
import gzip
import json
import sys
from layout import SEEDS,checkpoint,game_path,read,run,sha,write


def tally(r):
    result=read(run(r)/'development_results.json'); whole=Counter(); by_seed={}
    for s in SEEDS:
        arm=f'revised_{s}'; c=Counter(); cfg=read(checkpoint(r,arm))['decision']; margin=cfg['switch_margin']
        for scene in range(1,result['scenes']+1):
            loc=game_path(r,'development',arm,scene); receipt=read(loc/'completed.json'); attempt=loc/f"attempt-{receipt['attempt']}"; file=attempt/'trajectory.jsonl.gz'; assert sha(file)==read(attempt/'result.json')['trajectory_sha256']
            with gzip.open(file,'rt') as f:
                for line in f:
                    row=json.loads(line)
                    if not row['direction_gate']:continue
                    details=row['direction_scores'];ref=str(row['movement_reference_action']);active=row['direction_changed']; values=[v['score']-details[ref]['score'] for k,v in details.items() if k!=ref]
                    pre_candidate=any(v>0 for v in values); pre_margin=any(v>margin for v in values)
                    after_safety=any(item['eligible'] and item['score']>details[ref]['score']+margin for k,item in details.items() if k!=ref)
                    assert active == after_safety
                    c.update(decisions=1,retained_strong=not active,changed=active,positive_without_filters=pre_candidate,
                             retained_given_positive_utility=pre_candidate and not active,above_margin_without_safety=pre_margin,
                             retained_given_above_margin=pre_margin and not active,alternatives_survive_all_filters=after_safety)
        by_seed[arm]=dict(c);whole.update(c)
    gains=sum(result['first_divergence'].get(f'revised_{s}',{}).get('gain',0) for s in SEEDS);forget=sum(result['first_divergence'].get(f'revised_{s}',{}).get('forget',0) for s in SEEDS)
    def rate(a,b):return whole[a]/whole[b] if whole[b] else None
    rates={'all_multiopportunity_retention':rate('retained_strong','decisions'),'retention_among_any_higher_unfiltered_utility':rate('retained_given_positive_utility','positive_without_filters'),'retention_among_above_margin_before_safety':rate('retained_given_above_margin','above_margin_without_safety')}
    out={'scope':'Developer-only, all encountered multiple-direction decision states by learned policy. Before filters refers to predicted alternate utility above reference; after margins before safety also shown. A state with no alternate scoring higher is not a rejected proposal.', 'three_seed_first_divergences':{'fixed':gains,'forgotten':forget},'counts':dict(whole),'rates':rates,'per_seed':by_seed}
    write(run(r)/'scoring_behavior.json',out);print(out['three_seed_first_divergences'],dict(whole),rates)

if __name__=='__main__':tally(*sys.argv[1:])
