"""Exact matched full-game analysis with a one-deferral-per-opening scheduler audit."""
from collections import Counter, defaultdict
import json
import operator
import sys

from judge import audit_game, first_fork, stats, summarize_forks, verify_provenance
from layout import ARMS, HERE, game, lock, manifest, now, read, rnd, sha, write

OPS={'lt':operator.lt,'le':operator.le,'eq':operator.eq,'ge':operator.ge,'gt':operator.gt}


def check_one_deferral(rows, episode, clauses):
    used=0
    first=None
    counts=Counter()
    for row in rows:
        eligible=row['timing_choice_eligible']
        features=row['timing_features']
        match=eligible and all(features[c['feature']] is not None and OPS[c['op']](features[c['feature']],c['threshold']) for c in clauses)
        assert row['timing_once_used_before']==used
        assert row['timing_once_matching']==match and row['timing_once_allowed']==(eligible and not used)
        assert row['timing_once_suppressed_after_cap']==(match and bool(used))
        assert row['timing_deferred']==(match and not used)
        counts['subsequent_matching_decisions_suppressed']+=int(row['timing_once_suppressed_after_cap'])
        if row['timing_deferred']:
            assert first is None
            first=row['step']
            used+=1
        assert row['timing_once_used_after']==used
    assert used==episode['timing_once_deferrals'] and first==episode['timing_once_first_step']
    return counts


def report(round_id,split):
    r=int(round_id); folder=rnd(r); m=read(manifest(split)); frozen=read(lock(r,'K1_Pr')); clauses=frozen['clauses']; assert clauses
    independent=split!='development'
    alpha=read(HERE/'releases'/f'{split}.json')['alpha'] if independent else .025
    outcomes=[]; forks=[]; all_counts={a:Counter() for a in ARMS}; initials={}; fork_counts=defaultdict(Counter)
    for i,scene in enumerate(m['episodes'],1):
        traces={}; wins={}
        for arm in ARMS:
            state,rows,counts=audit_game(r,split,arm,i,scene)
            if arm.endswith('_Pr'):
                home=game(r,split,arm,i); attempt=read(home/'completed.json')['attempt']; ep=read(home/f'attempt-{attempt}/result.json')['episode']
                counts.update(check_one_deferral(rows,ep,clauses))
                assert counts['deferrals'] in (0,1)
            initials.setdefault(i,state); assert initials[i]==state
            all_counts[arm].update(counts);traces[arm]=rows;wins[arm]=counts['wins']
        outcomes.append([wins[a] for a in ARMS])
        for lib in ('K0','K1'):
            p0,pr=f'{lib}_P0',f'{lib}_Pr'
            case=first_fork(traces[p0],traces[pr],(wins[p0],wins[pr]),i,lib,scene['sc2_seed'])
            if case is None:continue
            if not independent:forks.append(case)
            fork_counts[lib].update(games=1,gained=wins[pr]>wins[p0],lost=wins[pr]<wins[p0],both_win=wins[p0]==wins[pr]==1,both_nonwin=wins[p0]==wins[pr]==0,first_gate_same_action=case['gate_actions_same'],no_action_difference=case['first_native_action_difference'] is None)
    if not independent:
        write(folder/'development_first_forks.json',forks);write(folder/'development_glm_examples.json',summarize_forks(forks))
    path=folder/f'{split}_outcomes.json';write(path,dict(arms=ARMS,values=outcomes,initials=initials))
    effects=stats(outcomes,alpha); primary=effects['Pr_minus_P0_K1']; interaction=effects['timing_by_library_interaction']
    passed=independent and primary['estimate']>0 and primary['exact_one_sided_p']<=alpha
    win_counts={a:c['wins'] for a,c in all_counts.items()}
    write(folder/f'{split}_report.json',dict(utc=now(),round=r,split=split,scenes=len(outcomes),native_games=len(outcomes)*4,primary_pass=passed,new_library_particularly_benefits=passed and interaction['lower_one_sided']>0,alpha=alpha,arms=all_counts,wins_by_arm=win_counts,first_fork_counts=fork_counts,effects=effects,protocol=sha(HERE/'protocol.json'),model=sha(lock(r,'K1_Pr')),baseline=sha(lock(r,'K1_P0')),manifest=sha(manifest(split)),outcomes_sha256=sha(path),interpretation='Each Pr arm can defer only on the first eligible distance match. All later eligible matches use the immediate scheduler. Both branches retain their native downstream responses to the first decision.'))
    print(json.dumps(dict(win_counts=win_counts,primary=primary,interaction=interaction,passed=passed),ensure_ascii=False))

if __name__=='__main__':
    if sys.argv[1]=='provenance':verify_provenance(sys.argv[2])
    else:report(*sys.argv[1:])
