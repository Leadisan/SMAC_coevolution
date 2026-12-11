"""Prespecified mechanism sample: first two recovered wins and first two lost wins, by manifest index."""
from concurrent.futures import ProcessPoolExecutor
from native_groups import HERE,read,write
from replay_audit import chunk
from replay_compare import actual
def run():
    rows=read(HERE/'scale_4.json')['cases'];table=[]
    for effect in (-1,1):
        selected=[r for r in rows if r['win']==effect][:2]
        for r in selected:
            idx=r['seed']-218600000+1
            base=HERE/'games/scale/4'/f'devhold_{idx:03}'/'base'
            alt=base.parent/'tree';table.append((r,base,alt))
    files=[d/'result.json' for _,a,b in table for d in (a,b) if not (d/'replay_metrics.json').exists()]
    with ProcessPoolExecutor(max_workers=2) as pool:
        for _ in pool.map(chunk,[files[i::2] for i in range(2) if files[i::2]]):pass
    evidence=[]
    for row,x,y in table:
        a=actual(x); b=actual(y)
        for r in (a,b):assert r['seed']==row['seed']
        evidence.append({'case':row,'original_native':a,'candidate_native':b})
    write(HERE/'scale_examples.json',evidence)
if __name__=='__main__':run()
