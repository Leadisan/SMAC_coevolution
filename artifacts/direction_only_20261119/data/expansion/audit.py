"""Check expansion sampling decisions, prefix equality, outcomes and per-action receipts."""
from collections import Counter
import hashlib
from pathlib import Path
import sys

from expand import HERE, include, held, read, digest, label, write


def audit():
    all_cases=read(HERE/'manifest.json')['episodes']; assert len(all_cases)==320
    hashes={};c=Counter();full=Counter();infit=Counter()
    for n,sc in enumerate(all_cases,1):
        seed=sc['sc2_seed']; p=HERE/'shards'/f'{seed}.json.gz'; z=read(p); hashes[p.name]=digest(p)
        assert z['protocol_sha256']==digest(HERE/'protocol.json') and z['whole_scene']==(n<=64 or held(seed))
        ref=HERE.parent/z['baseline_receipt'];g=read(ref); base=read(ref.parent/'trajectory.json.gz')
        assert z['scenario_sha']==g['episode']['scenario_sha256']==sc['sha256'] and g['episode']['complete']
        assert g['archive']['replay_sha256']==digest(ref.parent/'episode.SC2Replay') and g['trajectory_sha256']==digest(ref.parent/'trajectory.json.gz')
        c.update(games=1,steps=len(base),all_candidates=len(g['windows']))
        assert len(g['windows'])==len(z['sampling_frame']);chosen={e['step']:e for e in z['opportunities']}
        for w,frame in zip(g['windows'], z['sampling_frame']):
            t=w['step'];a=w['strong']; truth=label(base,t,g['episode'],ref.parent)
            admitted,p=include(seed,t,z['whole_scene'],truth['joint']); assert frame['strong_joint']==truth['joint'] and frame['included']==admitted
            assert frame['selection_probability']==p and (t in chosen)==admitted
            if not admitted:c['excluded_success']+=1;continue
            row=chosen[t]; assert row['before_sha256']==w['before_sha256'] and row['strong']==a and row['lower']==w['lower']
            assert set(map(int,row['branches']))==set(row['lower']) and row['weight']==1/p==row['sample_weight'] and row['selection_probability']==p
            c['included']+=1; c['included_positive_baseline']+=truth['joint']
            grp=full if z['whole_scene'] else infit
            grp.update(n=1,joint=truth['joint'],oracle=any(r['joint'] for r in row['branches'].values()))
            for name,x in row['branches'].items():
                direction=int(name); folder=HERE.parent/x['evidence']; episode=read(folder/'receipt.json.gz'); c['directions']+=1
                assert x['hash']==episode['episode']['replay_sha256']==digest(folder/'episode.SC2Replay')
                if a==direction:assert x==truth;continue
                assert episode['matched_prefix']==t-1 and episode['action']==direction
                other=read(folder/'trajectory.json.gz'); assert digest(folder/'trajectory.json.gz')==episode['trajectory_sha256']
                for key in ('before_sha256','manager_sha256','parent_hidden_before_sha256','parent_hidden_after_sha256','owner','target','masks','base_actions','invocation'):
                    assert [r.get(key) for r in base[:t]]==[r.get(key) for r in other[:t]]
                assert [r['actions'] for r in base[:t-1]]==[r['actions'] for r in other[:t-1]] and all(a1==other[t-1]['actions'][i] for i,a1 in enumerate(base[t-1]['actions']) if i!=row['owner'])
                assert x==label(other,t,episode['episode'],folder)
                c.update(forks=1,steps=len(other),matched_prefix_steps=t-1)
    write(HERE/'audit.json',dict(status='complete',scope='training expansion only',spec=digest(HERE/'protocol.json'),manifest=digest(HERE/'manifest.json'),counts=dict(c),full_stratum=dict(full),enriched_stratum=dict(infit),shards=hashes))
    print(c,full,infit)

if __name__=='__main__':audit()
