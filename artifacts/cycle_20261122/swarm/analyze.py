import gzip,json,math,statistics
from collections import defaultdict
from pathlib import Path
HERE=Path(__file__).resolve().parent
def read_case(p):
    d=json.loads((p/'result.json').read_bytes())
    with gzip.open(p/'trace.gz','rt') as f:rows=json.load(f)
    return d,rows
def quantify(split,mode,incumbent='forecast'):
    base=HERE/'games'/split/incumbent;alt=HERE/'games'/split/mode;cases=[]
    for f in sorted(alt.glob('*/result.json')):
        if not (base/f.parent.name/'result.json').exists():continue
        left,a=read_case(base/f.parent.name);right,b=read_case(f.parent)
        assert [left[k] for k in ('seed','scenario','initial')]==[right[k] for k in ('seed','scenario','initial')]
        first=None
        for r,t in zip(a,b):
            assert r[:3]==t[:3],(split,mode,f.parent.name,r[0])
            if r[3]!=t[3]:
                ids=[i for i,(x,y) in enumerate(zip(r[3],t[3])) if x!=y]
                first={'time':r[0],'actors':ids,'original':[r[3][i] for i in ids],'new':[t[3][i] for i in ids],
                       'alive':len(r[1]),'seen':len(r[2]),'kinds':[r[1]['u'+str(i)][0] for i in ids]}
                break
        if first is None:assert len(a)==len(b) and left['outcome']==right['outcome']
        units=a[0][1];c=max(math.dist(v[1],z[1]) for v in units.values() for z in units.values())<=6
        cases.append(dict(seed=left['seed'],base=left['outcome'],candidate=right['outcome'],compact=c,hydras=sum(v[0]==107 for v in units.values()),banes=sum(v[0]==9 for v in units.values()),first=first))
    return cases
if __name__=='__main__':
    import sys
    for a in sys.argv[2:]:
        ds=quantify(sys.argv[1],a);print(a,len(ds),sum(d['base']=='win' for d in ds),sum(d['candidate']=='win' for d in ds),[(d['seed'],d['candidate']) for d in ds if (d['base']=='win')!=(d['candidate']=='win')][:12])
        path=HERE/'analysis';path.mkdir(exist_ok=True)
        (path/f'{sys.argv[1]}_{a}.json').write_text(json.dumps(ds,indent=2)+'\n')
