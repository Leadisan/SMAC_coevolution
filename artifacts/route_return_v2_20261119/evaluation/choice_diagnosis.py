"""Secondary mechanistic comparison of each studied policy to the selected manual policy."""
from collections import Counter
import gzip
import json
from pathlib import Path
import sys

from evaluate import folder_for
from prepare import HERE, arms, read, sha, write
from audit import paired_prefix


def fetch(split, arm, scene):
    loc=folder_for(split,arm,scene)
    lock=read(loc/'completed.json')
    folder=loc/f"attempt-{lock['attempt']}"
    result=read(folder/'result.json')
    path=folder/'trajectory.jsonl.gz'
    assert sha(folder/'result.json')==lock['result_sha256'] and sha(path)==result['trajectory_sha256']
    with gzip.open(path,'rt') as stream:
        return [json.loads(line) for line in stream]


def window(rows, step):
    row=rows[step-1]
    q=row['route']
    remaining=[r for r in rows[step:] if r['invocation']==row['invocation'] and r['owner']==row['owner']]
    explicit=any(r['return_eligible'] and r['owner_action']==row['target']+6 and r['bound_attack_reset'] for r in remaining)
    hp=rows[min(step+3,len(rows))-1]['ally_hp_after'][row['owner']]
    return dict(action=row['owner_action'],projected=q['projected_exposure'].get(str(row['owner_action'])),standing=q['standing_exposure'],
                lower=q['lower_moves'],guard_compete=row['trainable_competition'],covered_after=q['same_roster_observed_exposure'],known=q['same_roster_observed_lower'] is not None,
                actual=q['move_accepted'] and q['displaced'] is True and q['same_roster_observed_lower'] is True,
                had_return=any(r['return_eligible'] for r in remaining), explicit_return=explicit, dead_four=hp<=0., loss_four=max(0.,row['owner_hp_before']-hp))


def main(split):
    ref=read(HERE/'selected_rule.json')['selected']+'_172'
    n=len(read(HERE/f'{split}_manifest.json')['episodes'])
    report={}
    for arm in arms():
        if arm==ref: continue
        scenes=[]
        counts=Counter()
        for scene in range(1,n+1):
            a=fetch(split,ref,scene); b=fetch(split,arm,scene)
            first=paired_prefix(a,b)
            counts['equivalent_entire_game'] += first is None
            if not first: continue
            step=first['step']
            x=window(a,step); y=window(b,step)
            counts['divergent_games']+=1
            counts['divergence_before_two_improvements']+=not x['guard_compete']
            counts['both_confirmed_lower']+=x['actual'] and y['actual']
            counts['more_predicted_exposure']+=x['projected'] is not None and y['projected'] is not None and y['projected']>x['projected']
            for key in ('explicit_return','actual','had_return'):
                counts[key+'_gains']+=y[key] and not x[key]
                counts[key+'_losses']+=x[key] and not y[key]
            scenes.append(dict(scene=scene,step=step,manual=x,candidate=y))
        report[arm]=dict(counts=counts,first_actual_divergences=scenes)
    write(HERE/f'{split}_behavior.json',dict(reference=ref,split=split,scenes=n,arms=report,definition='The first naturally differing action on the matched prefix for a scene. Downstream policies may differ too, except if their later actions are identical. These are descriptive policy comparisons, not causal isolated-action forks. Long-game weights and seeds remain paired.'))

if __name__=='__main__': main(sys.argv[1])
