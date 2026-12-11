"""Shared 300-seed primary outcomes and Holm-adjusted two-sided paired tests."""
from hashlib import sha256
import json
from math import comb
from pathlib import Path
HERE=Path(__file__).resolve().parent
T=HERE/'tactics/confirmation_300/games/F300'
R=HERE/'rescue/games/F300'
def read(p):return json.loads(p.read_text())
def score(directory,i):
    scenario=directory/f'{i:03d}'
    receipt=read(scenario/'completion.json')
    file=scenario/str(receipt['attempt'])/'result.json'
    assert sha256(file.read_bytes()).hexdigest()==receipt['sha']
    e=read(file)['episode']
    return e['sc2_seed'],e['scenario_sha256'],e['initial_state_sha256'],e['outcome']
def main():
    manifest=read(HERE/'tactics/confirmation_300/manifests/F300.json')
    entries={'base':T/'split_muster','formation':T/'form_only','bait':T/'tracked_bait','rotation':R/'rotate2'}
    rows=[]
    for i,scenario in enumerate(manifest['episodes'],1):
        r={k:score(v,i) for k,v in entries.items()};assert len(set(tuple(v[:3]) for v in r.values()))==1
        assert r['base'][:2]==(scenario['sc2_seed'],scenario['sha256']);rows.append({k:v[3] for k,v in r.items()})
    assert len(rows)==300
    sums={}
    for arm in ('formation','bait','rotation'):
        d=[(r[arm]=='win')-(r['base']=='win') for r in rows];g=d.count(1);l=d.count(-1)
        p=min(1.,2*sum(comb(g+l,i) for i in range(min(g,l)+1))/2**(g+l))
        sums[arm]={'baseline_wins':sum(r['base']=='win' for r in rows),'wins':sum(r[arm]=='win' for r in rows),'draws':sum(r[arm]=='draw' for r in rows),'gains':g,'losses':l,'raw_exact_p':p}
    lower=0.
    for i,(arm,stats) in enumerate(sorted(sums.items(),key=lambda v:v[1]['raw_exact_p'])):
        lower=max(lower,min(1.,(3-i)*stats['raw_exact_p']));stats['holm_p']=lower
    (HERE/'正式300对.json').write_text(json.dumps(sums,indent=2)+'\n');print(sums)
if __name__=='__main__':main()
