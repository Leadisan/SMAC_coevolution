"""Prospective 2s3z mirror test for SMAC. Build and validate geometry offline only.
This does not replace the frozen P9 or exchange layout function. The 16 cell labels
are for auditing, not observations. No outcome-dependent filtering or summoning.
"""
import numpy as np
import hashlib,json
from pathlib import Path
from collections import Counter
ROOT=Path(__file__).resolve().parent
S,Z='stalker','zealot'
def panel(seed):
    # Block randomization: every 16 consecutive seeds from a block boundary cover
    # all cells. All cells retain the same roster and 1+2+2 allied formation.
    block,offset=divmod(seed,16)
    cell=int(np.random.default_rng(block).permutation(16)[offset])
    lead=S if not cell&1 else Z
    early_s=bool(cell&2)
    front_s=bool(cell&4)
    aligned=bool(cell&8)
    rng=np.random.default_rng(seed)
    sign=int(rng.choice([-1,1]))
    cy=rng.uniform(13.25,18.75)
    def loc(x,y):return [x+rng.uniform(-.18,.18),cy+sign*y+rng.uniform(-.18,.18)]
    # Covering pair and second pair can approach along different directions.
    allies=[loc(14.55,0),loc(7.0,2.20),loc(6.55,4.45),loc(3.25,-6.3),loc(3.65,-8.7)]
    edge=6.4 if aligned else -6.4
    enemies=[loc(18.65,-1.20),loc(18.65,1.20),loc(25.00,edge),loc(27.9,edge+2.4),loc(27.85,edge-2.4)]
    roster=[S,S,Z,Z,Z]
    def spare(pair):return [S]*(2-pair.count(S))+[Z]*(3-pair.count(Z))
    pair=[S,Z] if early_s else [Z,Z]
    allies_order=[lead]+rng.permutation(pair).tolist()
    allies_order+=rng.permutation(spare(allies_order)).tolist()
    contact=[S,Z] if front_s else [Z,Z]
    enemy_order=rng.permutation(contact).tolist()+rng.permutation(spare(contact)).tolist()
    assert sorted(roster)==sorted(allies_order)==sorted(enemy_order)
    # Two bits specify where each side's ranged units are initially allocated.
    return dict(seed=seed,ally_team=allies_order,enemy_team=enemy_order,
                ally_start_positions=allies,enemy_start_positions=enemies,
                meta=dict(seed=seed,cell=cell,vanguard=lead,far=False,shift=False,
                          early_stalker=early_s,contact_stalker=front_s,reserve_same_side=aligned))
def check(c):
    a,e=map(np.array,(c['ally_start_positions'],c['enemy_start_positions']))
    p=np.vstack((a,e))
    assert (p.min()>2) and (p.max()<30)
    assert ((a[:,0]>12).sum()==1 and a[0,0]>12)
    assert np.min(np.linalg.norm(p[:,None]-p,axis=2)+np.eye(10)*50)>1.6
    gap=np.linalg.norm(a[1:]-a[0],axis=1)
    assert 7.2<gap.min()<9.5 and min(gap[2:])>11
    assert np.max(np.linalg.norm(e[:2]-a[0],axis=1))<5.3
    assert np.min(np.linalg.norm(e[2:]-a[0],axis=1))>9
    # Verify which side the reserve is on without passing the labels to policies.
    assert (np.sign(e[2,1]-a[0,1])==np.sign(a[1,1]-a[0,1]))==c['meta']['reserve_same_side']
def main():
    seen=set();summary={}
    for name,base,n in [('practice_demo',38240000,512),('validation_demo',38340000,64),('test_demo',38440000,160)]:
        assert base%16==n%16==0
        cases=[panel(seed)for seed in range(base,base+n)]
        for c in cases:
            check(c)
            blob=json.dumps([c['ally_start_positions'],c['enemy_start_positions']],sort_keys=True)
            assert blob not in seen
            seen.add(blob)
        counts=Counter(c['meta']['cell']for c in cases)
        assert len(counts)==16 and min(counts.values())==n//16
        summary[name]=dict(first=base,n=n,per_cell=n//16,
            panel_hash=hashlib.sha256(json.dumps(cases,sort_keys=True).encode()).hexdigest())
    (ROOT/'panel_check.json').write_text(json.dumps(summary,indent=2)+'\n')
    print('Verified',len(seen),'coordinate specifications only; SC2 steps=0')
if __name__=='__main__':main()
