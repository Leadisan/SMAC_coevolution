"""Check first-action changes against stable opportunities on an identical bound target and horizon."""
from pathlib import Path
import sys
from audit import HERE as MAIN, read, write, checked, run, local, BASE
from behavior import compare_prefix


def stable_before_death(rows,death,k,targets):
    if k<0 or k+2>=len(rows)-1 or rows[k+2]['step']>=death:
        return set()
    return set.intersection(*(set(local.frame(rows[j],rows[j+1])['isolated']) for j in range(k,k+3)))&targets


def main(where,arm,n):
    here=MAIN/'confirmation_300' if where=='F300' else MAIN/'bait_64' if where=='L64' else MAIN
    run.native.HERE=run.HERE=here
    local.tracker.home=run.home
    cases=[]
    for i,sc in enumerate(read(run.manifest(where))['episodes'][:n],1):
        old,base=checked(where,BASE,i,sc);new,candidate=checked(where,arm,i,sc)
        j=compare_prefix(base,candidate)
        if j is None:continue
        t=candidate[j]['tactic']
        targets={t['target']} if t.get('target') else {f'e{k}' for k in range(5)}
        seen={}
        for side,a,rows in [('old',BASE,base),('new',arm,candidate)]:
            first=min((e['step'] for e in local.tracker.deaths(where,a,i)),default=len(rows))
            had=stable_before_death(rows,first,j-2,targets)
            found=set()
            for k in range(j+1,j+5):
                found.update(stable_before_death(rows,first,k,targets))
            seen[side]=sorted(found-had)
        cases.append(dict(seed=sc['sc2_seed'],first_divergence=j+1,bound_targets=sorted(targets),**seen))
    data=dict(pairs=n,divergent=len(cases),old_qualifying=sum(bool(q['old']) for q in cases),new_qualifying=sum(bool(q['new']) for q in cases),
        same_target_only_candidate=[q['seed'] for q in cases if set(q['new'])-set(q['old'])],
        same_target_only_control=[q['seed'] for q in cases if set(q['old'])-set(q['new'])],
        definition='First divergent command. Exclude target already satisfying a three-start streak ending at the shared start. Count streaks on a specific target beginning one to four decisions after that command, before the first native death. Bait and isolation use the originally bound enemy, formation can match any enemy. Candidate-only and control-only refer to the same target and matched horizon.',
        cases=cases)
    write(here/'reports'/f'{where}_{n}_{arm}_created.json',data)
    print(where,arm,{k:(len(v) if isinstance(v,list) else v) for k,v in data.items() if k not in ('cases','definition')})


if __name__=='__main__':
    split,arms,count=sys.argv[1:]
    for arm in arms.split(','):main(split,arm,int(count))
