"""Paired comparison against the previous frozen release, including unchanged games."""
import gzip
import json
from collections import Counter
from pathlib import Path
import sys
HERE=Path(__file__).resolve().parent
MAIN=HERE.parent/'protoss'
def get(home):
    receipt=json.loads((home/'completion.json').read_text())
    p=home/str(receipt['attempt'])
    d=json.loads((p/'result.json').read_text())
    return d['episode'],p
def trace(p):
    with gzip.open(p/'trace.jsonl.gz','rt') as f:return [json.loads(a) for a in f]
def compare(split,mode):
    out=[]
    for x in sorted((HERE/'games'/split/mode).glob('*/completion.json')):
        y=MAIN/'games'/split/'four_unit'/x.parent.name
        if not (y/'completion.json').exists():continue
        a,p=get(y);b,q=get(x.parent)
        assert all(a[k]==b[k] for k in ['scenario_sha256','sc2_seed','initial_state_sha256'])
        t,u=trace(p),trace(q);first=None
        for l,r in zip(t,u):
            assert l['before']==r['before'] and l['masks']==r['masks'] and l['p0']==r['p0']
            if l['actions']!=r['actions']:first=l['step'];break
        if first is None:assert (a['outcome'],len(t))==(b['outcome'],len(u))
        out.append(dict(scene=int(x.parent.name),seed=a['sc2_seed'],n_colossi=sum(z[0]==4 for z in t[0]['allies'].values()),
                        base=a['outcome'],candidate=b['outcome'],first_difference=first))
    return out
if __name__=='__main__':
    split=sys.argv[1]
    for arm in sorted(p.name for p in (HERE/'games'/split).iterdir()):
        z=compare(split,arm);c=Counter((k['base']=='win',k['candidate']=='win') for k in z)
        print(arm,len(z),sum(k['candidate']=='win' for k in z),c[False,True],c[True,False])
        if len(sys.argv)>2:
            folder=HERE/'results';folder.mkdir(exist_ok=True)
            (folder/(split+'_'+arm+'.json')).write_text(json.dumps(z,indent=2)+'\n')
