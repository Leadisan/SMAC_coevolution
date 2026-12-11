"""Reconstruct a fixed opening branch using full native development games only."""
from collections import Counter
import gzip
import json
from pathlib import Path
import sys

from native import HERE,STUDY,arm_path,home,manifest,read,sha,verify
sys.path.insert(0,str(STUDY))
from formation import COMPACT,SPREAD,REGISTRY,DIAMETER_LIMIT,initial_diameter


def load(arm,i,scenario):
    marker=home('dev',arm,i)/'completion.json'
    if not marker.exists():return None
    receipt=read(marker)
    folder=marker.parent/str(receipt['attempt'])
    result=read(folder/'result.json')
    assert receipt['sha']==sha(folder/'result.json')
    assert read(folder/'exit.json')['code']==0
    assert result['arm']==arm and result['split']=='dev' and result['scene']==i
    assert result['arm_sha']==sha(arm_path(arm)) and result['manifest_sha']==sha(manifest('dev'))
    assert result['episode']['complete'] and result['episode']['scenario_sha256']==scenario['sha256']
    assert sha(folder/'trace.jsonl.gz')==result['trace_sha']
    with gzip.open(folder/'trace.jsonl.gz','rt') as stream:
        opening=json.loads(next(stream))
    points=[u[1] for u in opening['allies'].values()]
    return {'group':'compact' if initial_diameter(points)<=DIAMETER_LIMIT else 'spread',
            'initial':result['episode']['initial_state_sha256'],'outcome':result['episode']['outcome']}


def summarize(rows):
    wins=Counter(y for x,y in rows)
    return dict(n=len(rows),wins=wins['win'],losses=wins['loss'],draws=wins['draw'],
                gained=sum(x!='win' and y=='win' for x,y in rows),
                lost=sum(x=='win' and y!='win' for x,y in rows))


def run():
    scenes=read(manifest('dev'))['episodes']
    assert len(scenes)==64
    arms=COMPACT+SPREAD
    models={a:sha(arm_path(a)) for a in arms}
    for a in arms:verify(read(arm_path(a))['sources'])
    rows={}
    for i,sc in enumerate(scenes,1):
        observed={arm:load(arm,i,sc) for arm in arms}
        b=observed['incumbent']
        if b is None:continue
        assert all((r['initial'],r['group'])==(b['initial'],b['group']) for r in observed.values() if r)
        rows[i]=(b['group'],{a:r['outcome'] if r else None for a,r in observed.items()})
    strat={}
    for arm in arms:
        strat[arm]={group:summarize([(v['incumbent'],v[arm]) for g,v in rows.values() if g==group and v[arm] is not None]) for group in ('compact','spread')}
    mixtures={}
    for key,(c,s) in REGISTRY.items():
        chosen=[(v['incumbent'],v[c if g=='compact' else s]) for g,v in rows.values()]
        mixtures[key]=summarize([(b,k) for b,k in chosen if k is not None])
    complete=all(v['compact']['n']+v['spread']['n']==len(scenes) for v in strat.values())
    summary=dict(all_arms_complete=complete,arms=sorted(arms),dependencies=models,rule='The first public allied diameter <=6 chooses compact; else spread. Fixed for the episode.',single_arm=strat,combinations=mixtures)
    (HERE/'opening_development.json').write_text(json.dumps(summary,indent=2)+'\n')
    print('All 6 arms completed all 64 games:',complete)
    for a,out in strat.items():print(a,[(s,v['wins'],v['n']) for s,v in out.items()])
    print('combinations',[(a,v['wins'],v['n']) for a,v in mixtures.items()])

if __name__=='__main__':run()
