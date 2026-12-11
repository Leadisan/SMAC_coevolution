"""Paired scene-wise analysis with source, trace, native replay and return-code audit."""
from collections import Counter
import gzip
import math
from pathlib import Path
import sys
import numpy as np
from native import HERE,ROOT,SIZES,arm_path,home,manifest,read,sha,verify,write


def wilson(w,n):
    z=1.959963984540054
    p=w/n;den=1+z*z/n
    width=z*math.sqrt((p*(1-p)+z*z/(4*n))/n)
    return [(p+z*z/(2*n)-width)/den,(p+z*z/(2*n)+width)/den]


def comparison(results):
    n=len(results)
    old=Counter(r['baseline'] for r in results);new=Counter(r['candidate'] for r in results)
    diffs=np.array([int(r['candidate']=='win')-int(r['baseline']=='win') for r in results])
    dc=Counter(diffs)
    g,l=int(dc[1]),int(dc[-1])
    discord=g+l
    p=1. if not discord else min(1,2*sum(math.comb(discord,i) for i in range(min(g,l)+1))/2**discord)
    counts=np.random.default_rng(12001).multinomial(n,np.array([g,l,n-g-l])/n,size=50000)
    delta_ci=np.quantile((counts[:,0]-counts[:,1])/n,[.025,.975]).tolist()
    return dict(n=n,baseline=dict(old),candidate=dict(new),candidate_wilson95=wilson(new['win'],n),net=g-l,gained=g,lost=l,win_delta=(g-l)/n,win_delta_paired_ci95=delta_ci,mcnemar_two_sided=p,changed_games=sum(r['actual_first_divergence'] is not None for r in results),override_games=sum(r['overrides']>0 for r in results))


def checked(split,arm,i,sc):
    run=home(split,arm,i);rc=read(run/'completion.json');folder=run/str(rc['attempt'])
    ex=read(folder/'exit.json');assert ex['code']==0
    result=read(folder/'result.json');assert rc['sha']==sha(folder/'result.json')
    ep=result['episode'];trace=folder/'trace.jsonl.gz'
    assert result['arm']==arm and result['scene']==i and result['split']==split
    assert result['arm_sha']==sha(arm_path(arm)) and result['manifest_sha']==sha(manifest(split))
    assert result['trace_sha']==sha(trace) and ep['replay_sha256']==result['archive']['replay_sha256']==sha(folder/'episode.SC2Replay')
    assert ep['complete'] and ep['balance_audit']['passed'] and (ep['scenario_sha256'],ep['sc2_seed'])==(sc['sha256'],sc['sc2_seed'])
    import json
    with gzip.open(trace,'rt') as f:rows=[json.loads(s) for s in f]
    assert len(rows)==ep['steps'] and rows[-1]['done'] and not any(q['done'] for q in rows[:-1])
    assert all(all(m[a] for m,a in zip(q['masks'],q['actions'])) for q in rows)
    return ep,rows


def paired(split,arm,limit=None):
    verify(read(arm_path(arm))['sources'])
    out=[]
    for i,s in enumerate(read(manifest(split))['episodes'][:limit],1):
        base,ref=checked(split,'incumbent',i,s);cand,rows=checked(split,arm,i,s)
        assert base['initial_state_sha256']==cand['initial_state_sha256']
        first=None
        for idx,(x,y) in enumerate(zip(ref,rows),1):
            assert x['before']==y['before'] and x['masks']==y['masks'] and x['actions']==y['p0'],(i,idx)
            if x['actions']!=y['actions']:
                first=idx
                break
        if first is None:assert len(ref)==len(rows) and base['outcome']==cand['outcome']
        cfg=s['episode_config'];roster=cfg['team_gen']['ally_team'];assert roster==cfg['team_gen']['enemy_team']
        kind='surrounded' if all(pt==[16.,16.] for pt in cfg['ally_start_positions']['item']) else 'reflect'
        changes=[idx for idx,x in enumerate(rows,1) if x['changed']]
        out.append(dict(split=split,scene=i,seed=s['sc2_seed'],layout=kind,has_colossus='colossus' in roster,n_zealot=roster.count('zealot'),n_stalker=roster.count('stalker'),n_colossus=roster.count('colossus'),baseline=base['outcome'],candidate=cand['outcome'],baseline_steps=base['steps'],candidate_steps=cand['steps'],overrides=len(changes),actual_first_divergence=first))
    return out


def run(split,arm):
    if split!='dev' and arm!='identity':
        selection=read(HERE/'selected.json');assert selection['arm']==arm and selection['arm_sha']==sha(arm_path(arm))
    if split=='both':
        data=[]
        for key in ['A','B']:data+=read(HERE/'reports'/arm/f'{key}_pairs.json')
    else:
        data=paired(split,arm,3 if arm=='identity' else None)
    summary=comparison(data);groups={}
    for label,criterion in [('layout',lambda r:r['layout']),('has_colossus',lambda r:str(r['has_colossus'])),('split',lambda r:r['split'])]:
        groups[label]={str(v):comparison([r for r in data if criterion(r)==v]) for v in sorted({criterion(r) for r in data})}
    summary['strata']=groups
    if split=='both':summary['stable_by_70_percent_per_batch']=all(x['candidate'].get('win',0)>=105 for x in groups['split'].values())
    write(HERE/'reports'/arm/f'{split}_pairs.json',data)
    write(HERE/'reports'/arm/f'{split}.json',summary)
    print(arm,split,{k:v for k,v in summary.items() if k!='strata'},flush=True)
if __name__=='__main__':run(*sys.argv[1:])
