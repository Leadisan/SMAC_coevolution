"""Signed win differences and predeclared Holm adjustment on the same 300 simulations."""
from collections import Counter
import math
from pathlib import Path
from formal_panel_bait import HERE, RESCUE, ROOT, ARM, N, SPLIT, BASE, PANEL, read, sha, write


def exact(g,l):
    d=g+l
    return min(1.,2*sum(math.comb(d,k) for k in range(min(g,l)+1))/2**d) if d else 1.


def verified(folder,arm,i,ep):
    game=folder/'games'/SPLIT/arm/f'{i:03d}'
    rc=read(game/'completion.json');loc=game/str(rc['attempt'])
    r=read(loc/'result.json');run=r['episode']
    assert rc['sha']==sha(loc/'result.json') and read(loc/'exit.json')['code']==0
    assert r['arm']==arm and r['split']==SPLIT and r['scene']==i and r['arm_sha']==sha(folder/'arms'/f'{arm}.json')
    assert r['manifest_sha']==sha(folder/'manifests'/f'{SPLIT}.json')
    assert run['sc2_seed']==ep['sc2_seed'] and run['scenario_sha256']==ep['sha256']
    assert run['complete'] and run['balance_audit']['passed'] and run['replay_sha256']==r['archive']['replay_sha256']==sha(loc/'episode.SC2Replay')
    return run['outcome'],run['initial_state_sha256']


def main():
    lock=read(PANEL);episodes=read(HERE/'manifests'/f'{SPLIT}.json')['episodes']
    assert len(episodes)==N
    arms=lock['hypotheses'];rows={arm:[] for arm in arms}
    for i,ep in enumerate(episodes,1):
        control,initial=verified(HERE,BASE,i,ep)
        for arm in arms:
            directory=RESCUE if arm=='rotate2' else HERE
            win,state=verified(directory,arm,i,ep)
            assert initial==state
            rows[arm].append((control,win))
    z={}
    for a,pairs in rows.items():
        g=sum(old!='win' and new=='win' for old,new in pairs)
        l=sum(old=='win' and new!='win' for old,new in pairs)
        z[a]=dict(pairs=N,baseline=Counter(old for old,_ in pairs),candidate=Counter(new for _,new in pairs),
            gained=g,lost=l,win_delta=(g-l)/N,p_raw=exact(g,l))
    ordered=sorted(arms,key=lambda a:(z[a]['p_raw'],a))
    prior=0.
    for i,a in enumerate(ordered):
        remaining=len(ordered)-i
        adj=min(1,max(prior,remaining*z[a]['p_raw']))
        z[a].update(holm_rank=i+1,rank_cutoff=.05/remaining,p_holm=adj,passes_holm=adj<=.05,
                    admits_win_evidence=adj<=.05 and z[a]['win_delta']>0)
        prior=adj
    write(HERE/'reports/panel_holm.json',dict(lock=sha(PANEL),n=N,alpha=.05,results=z))
    print(z,flush=True)


if __name__=='__main__':main()
