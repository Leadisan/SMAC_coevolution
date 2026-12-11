"""Trace the original owner and bound target from confirmed lower exposure to skill exit."""
from collections import Counter,defaultdict
import json
from pathlib import Path
import sys

ROOT=Path(__file__).resolve().parent
sys.path.insert(0,str(ROOT/'model'))
from ability import game,SEEDS

def run(split):
    n=8 if split=='development' else 24
    groups={}
    for gate in ('injured','old'):
        for kind in ('parent','control','revised','human'):
            counts=Counter()
            injuries=defaultdict(Counter)
            cases={}
            for seed in ((172,) if kind in ('parent','human') else SEEDS):
                for scene in range(1,n+1):
                    rows,outcome=game(split,f'{gate}_{kind}_{seed}',scene)
                    by=defaultdict(list)
                    for row in rows:
                        if row['owner'] is not None:by[row['invocation']].append(row)
                    for inv,g in by.items():
                        w=next((r for r in g if r['route_eligible']),None)
                        if not w:continue
                        q=w['route']
                        if not(q['move_accepted'] and q['displaced'] and q['same_roster_observed_lower'] is True):continue
                        counts['physical']+=1
                        later=[r for r in g if r['step']>w['step']]
                        elig=[r for r in later if r['return_eligible']]
                        end=g[-1]['option_end']
                        if any(r['bound_attack_reset'] for r in elig):tag='returned'
                        elif elig:tag='owner_submitted_bound_but_no_reset'
                        else:tag='no_further_legal_bound_ready_in_call'
                        counts[tag]+=1
                        injuries[tag][end]+=1
                        if tag=='no_further_legal_bound_ready_in_call':
                            category='remaining_target_always_illegal' if not any(r['masks'][r['owner']][r['bound_target_action']] for r in later) else 'remaining_target_legal_on_some_step'
                            if not later:category='move_on_exit_step'
                            counts[category]+=1
                        case=f'{tag}/{end}'
                        if case not in cases:
                            cases[case]=dict(scene=scene,seed=seed,step=w['step'],u=w['owner'],e=w['target'],inv=inv,
                               exposure_start=q['standing_exposure'],exposure_next=q['same_roster_observed_exposure'],
                               actor_actions=[r['owner_action'] for r in g if r['step']>=w['step']],
                               future_bound_legal=[bool(r['masks'][r['owner']][r['bound_target_action']]) for r in later],
                               future_owner_cd=[r['owner_cd'] for r in later],outcome=outcome)
            groups[f'{gate}_{kind}']=dict(counts=counts,end_reason_by_status=injuries,first_examples=cases)
    p=ROOT/f'{split}_handoff.json'
    p.write_text(json.dumps(dict(split=split,groups=groups,unit='invocations with a confirmed physical reduction'),indent=2)+'\n')
    print(split,groups['injured_revised']['counts'],dict(groups['injured_revised']['end_reason_by_status']))
if __name__=='__main__':run(sys.argv[1])
