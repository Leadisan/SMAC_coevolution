"""Evaluate both timelines with identical frozen unit identities, location and time budget."""
from collections import Counter
import gzip
import json
import math
import sys
from audit import HERE as MAIN, ROOT, BASE, run, read, write, checked
from behavior import submitted_move, ordered, fired, option


def evaluate(rows, hidden, j, a, e, receivers, anchor):
    history=[]
    coverage_first=None
    for k in range(j,min(j+5,len(rows)-1)):
        row,after=rows[k:k+2]
        src=row['visible_enemies'].get(e);dst=after['visible_enemies'].get(e)
        if not src or not dst or a not in row['allies'] or a not in after['allies']:
            continue
        fa,fb=hidden['frames'][k:k+2]
        old_friend=row['allies'][a][1];new_friend=after['allies'][a][1]
        ally_motion=(submitted_move(row,after,a) and math.dist(new_friend,anchor)+.05<math.dist(old_friend,anchor))
        enemy_motion=math.dist(dst[1],anchor)+.05<math.dist(src[1],anchor)
        has_order=[e,a] in fa['enemy_targets']
        keeps_order=has_order and [e,a] in fb['enemy_targets']
        legal=all(option(row,b,e) for b in receivers)
        if coverage_first is None and legal and k>j:
            coverage_first=k
        history.append(dict(k=k+1,with_order=has_order,continuous_8_loop_endpoints=keeps_order,
                            bait_toward_anchor=ally_motion,foe_toward_anchor=enemy_motion,
                            pair_ready=legal))
    shooters=set()
    if coverage_first is not None:
        for k in range(coverage_first,min(len(rows)-1,coverage_first+3)):
            for b in receivers:
                if b in rows[k]['allies'] and ordered(rows[k],b,e) and fired(rows[k],rows[k+1],b):
                    shooters.add(b)
    chase_steps=[h['k'] for h in history if h['continuous_8_loop_endpoints'] and h['bait_toward_anchor'] and h['foe_toward_anchor']]
    coverage_step=coverage_first+1 if coverage_first is not None else None
    before_cover=coverage_step is not None and any(s<coverage_step for s in chase_steps)
    return dict(chase=bool(chase_steps),coverage=coverage_step,shooters=sorted(shooters),
                both_shot=len(shooters)==2,
                complete=bool(before_cover and len(shooters)==2),
                history=history)


def main(which,arm):
    here=MAIN if which=='development' else MAIN/'confirmation_300' if which=='formal' else MAIN/'bait_64'
    split,n=('D2',32) if which=='development' else ('F300',300) if which=='formal' else ('L64',64)
    run.native.HERE=run.HERE=here
    pairs=read(here/'reports'/f'{split}_{n}_{arm}_observed.pairs.json')
    records=[]
    for p in pairs:
        if not p['new']['pulls']:
            continue
        seed,idx=p['seed'],p['scene']
        sc=read(run.manifest(split))['episodes'][idx-1]
        old,baseline=checked(split,BASE,idx,sc);new,candidate=checked(split,arm,idx,sc)
        j=next(k for k,r in enumerate(candidate) if r['tactic']['phase']=='pull')
        # Binding and start are reproducible under the same executed native prefix.
        assert (p['divergence'] is None or j+1<=p['divergence']) and candidate[j]['before']==baseline[j]['before']
        t=candidate[j]['tactic']
        data=dict(seed=seed,step=j+1,actor=t['actor'],target=t['target'],receivers=t['receivers'],anchor=t['anchor'])
        for side,rows,label,ep in [('old',baseline,BASE,old),('new',candidate,arm,new)]:
            source=here/'offline'/label/'games'/f'{seed}.json.gz'
            if which=='development' and side=='old':
                source=ROOT/'artifacts/opponent_skill_audit_20261120/opponent/games'/f'{seed}.json.gz'
            raw=json.loads(gzip.decompress(source.read_bytes()))
            assert raw['replay_sha256']==ep['replay_sha256']
            data[side]=evaluate(rows,raw,j,t['actor'],t['target'],t['receivers'],t['anchor'])
        records.append(data)
    counts={side:{k:sum(bool(r[side][k]) for r in records) for k in ('chase','coverage','both_shot','complete')} for side in ('old','new')}
    gained=[r['seed'] for r in records if r['new']['complete'] and not r['old']['complete']]
    lost=[r['seed'] for r in records if r['old']['complete'] and not r['new']['complete']]
    discordant=len(gained)+len(lost)
    p=(min(1.,2*sum(math.comb(discordant,i) for i in range(min(len(gained),len(lost))+1))/2**discordant) if discordant else 1.)
    result=dict(episodes=n,bound_opportunities=len(records),counts=counts,complete_gained_seeds=gained,complete_lost_seeds=lost,
                definition='Public bindings, same native opening and command prefix. Five observed decision starts from first pull to reach coverage, before that same-target player-2 attack order on bait at both ends of an 8-loop window in which both units physically advance toward the original anchor. Both named receivers must issue accepted orders on the held target with own cooldown reset in next three decision starts after first simultaneous physical/legal coverage. Exactly the same post-hoc measurement on frozen control. This stricter comparison excludes pre-existing coverage at original invocation by construction.',
                records=records)
    write(here/'reports'/f'{split}_{n}_{arm}_matched_pursuit.json',result)
    write(here/'reports'/f'{split}_{n}_{arm}_mechanism_test.json',dict(paired_episodes=n,success_gained=len(gained),success_lost=len(lost),two_sided_exact_p=p,scope='Secondary predeclared mechanism only; no whole-game win claim.'))
    print(counts,'paired gains',len(gained),'losses',len(lost),'mechanism p',p)


if __name__=='__main__':
    main(*sys.argv[1:])
